import os
import socket
import unittest
from typing import Any, Callable, Dict, List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from ddp import DistributedDataParallel
from zero import DistributedOptimizer
from model import ToyModel


def find_free_port() -> int:
    """Return an unused TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _worker(
    rank: int,
    world_size: int,
    port: int,
    fn: Callable,
    result_dict: Dict[int, Any],
    args_tuple: tuple,
) -> None:
    """Generic worker spawned by run_distributed.

    Args:
        rank: Local rank assigned to this process.
        world_size: Total number of processes.
        port: TCP port for the rendezvous master.
        fn: The user-supplied test function to execute.
        result_dict: Shared dict for collecting per-rank return values.
        args_tuple: Extra positional arguments forwarded to fn.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        result = fn(rank, world_size, *args_tuple)
        if result is not None:
            result_dict[rank] = result
    finally:
        dist.destroy_process_group()


def run_distributed(
    fn: Callable,
    world_size: int = 2,
    args: tuple = (),
) -> Dict[int, Any]:
    """Spawn world_size processes each running fn(rank, world_size, *args).

    Args:
        fn: Worker function with signature (rank, world_size, *args) -> Any.
        world_size: Number of processes to spawn.
        args: Extra positional arguments forwarded to fn.

    Returns:
        A dict mapping rank to the value returned by fn on that rank.
    """
    port = find_free_port()
    ctx = mp.get_context("spawn")
    result_dict = ctx.Manager().dict()
    mp.spawn(
        _worker,
        args=(world_size, port, fn, result_dict, args),
        nprocs=world_size,
        join=True,
    )
    return dict(result_dict)


class ReferenceTrainer:
    """Single-process trainer that mimics the same precision path as ZeRO-1.

    Precision path:
        bf16 model params -> bf16 forward/backward -> upcast grad to fp32
        -> fp32 Adam step -> downcast updated params back to bf16.

    Args:
        model: The model to train (will be moved to CUDA and cast to bf16).
        lr: Learning rate for Adam.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-3):
        self.model = model.cuda().bfloat16()
        self.fp32_params: List[torch.nn.Parameter] = [
            torch.nn.Parameter(p.data.float().clone(), requires_grad=False)
            for p in self.model.parameters()
        ]
        self.adam = torch.optim.Adam(self.fp32_params, lr=lr)

    def train_step(self, x: torch.Tensor) -> torch.Tensor:
        """Run one training step: forward, backward, and optimiser update.

        Args:
            x: Input tensor (bf16, on CUDA).

        Returns:
            Detached forward output.
        """
        for p, fp32 in zip(self.model.parameters(), self.fp32_params):
            p.data.copy_(fp32.data.bfloat16())

        output = self.model(x)
        loss = output.sum()
        loss.backward()

        for fp32_param, model_param in zip(self.fp32_params, self.model.parameters()):
            fp32_param.grad = model_param.grad.float()
            model_param.grad = None

        self.adam.step()
        self.adam.zero_grad()

        return output.detach()

    def get_bf16_params(self) -> List[torch.Tensor]:
        """Return bf16-downcast copies of the current fp32 master parameters."""
        return [p.data.bfloat16() for p in self.fp32_params]


def _multi_step_worker(
    rank: int,
    world_size: int,
    state_dict_cpu: dict,
    num_steps: int,
    hidden_dim: int,
    num_layers: int,
) -> List[List[torch.Tensor]]:
    """Worker: train N steps with ZeRO-1, collect params after each.

    Args:
        rank: Local rank.
        world_size: Total number of ranks.
        state_dict_cpu: Initial model state dict (on CPU).
        num_steps: Number of training steps to run.
        hidden_dim: Hidden dimension for ToyModel.
        num_layers: Number of MLP layers.

    Returns:
        A list of length num_steps, where each element is a list of
        bf16 param tensors (on CPU) after that step.
    """
    model = ToyModel(hidden_dim=hidden_dim, num_layers=num_layers).cuda().bfloat16()
    model.load_state_dict({k: v.cuda() for k, v in state_dict_cpu.items()})

    ddp = DistributedDataParallel(model, rank, world_size)
    optimizer = DistributedOptimizer(ddp, lr=1e-3)

    collected: List[List[torch.Tensor]] = []
    for step in range(num_steps):
        optimizer.zero_grad()

        torch.manual_seed(step * 100 + 1)
        x = torch.randn(
            4,
            hidden_dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        output = model(x)
        loss = output.sum() / world_size
        loss.backward()

        ddp.sync_grads()
        optimizer.step()

        all_params = [v.cpu().clone() for v in ddp.param_buffer.get_views()]
        collected.append(all_params)

    return collected


class TestZeROTraining(unittest.TestCase):
    """End-to-end multi-step training correctness tests.

    Verifies that ZeRO-1 training produces bit-exact identical parameters
    as single-process reference training that follows the same precision
    path (bf16 forward/backward, fp32 Adam, bf16 writeback).
    """

    def _run_multi_step(
        self,
        world_size: int,
        num_steps: int = 5,
        hidden_dim: int = 32,
        num_layers: int = 3,
    ) -> None:
        """Run num_steps of training with both reference and ZeRO-1, compare
        parameters after every step.

        Args:
            world_size: Number of ZeRO-1 ranks.
            num_steps: Number of training iterations.
            hidden_dim: Hidden dimension for ToyModel.
            num_layers: Number of MLP layers.
        """
        torch.manual_seed(42)
        ref_model = ToyModel(hidden_dim=hidden_dim, num_layers=num_layers)
        state_cpu = {k: v.cpu().clone() for k, v in ref_model.state_dict().items()}
        ref_trainer = ReferenceTrainer(ref_model, lr=1e-3)

        ref_params_per_step: List[List[torch.Tensor]] = []
        for step in range(num_steps):
            torch.manual_seed(step * 100 + 1)
            x = torch.randn(
                4,
                hidden_dim,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            ref_trainer.train_step(x)
            ref_params_per_step.append(
                [p.cpu().clone() for p in ref_trainer.get_bf16_params()]
            )

        results = run_distributed(
            _multi_step_worker,
            world_size=world_size,
            args=(state_cpu, num_steps, hidden_dim, num_layers),
        )

        for step in range(num_steps):
            ref_params = ref_params_per_step[step]
            for rank in range(world_size):
                zero_params = results[rank][step]
                self.assertEqual(len(zero_params), len(ref_params))
                for i, (zp, rp) in enumerate(zip(zero_params, ref_params)):
                    torch.testing.assert_close(
                        zp,
                        rp,
                        atol=0,
                        rtol=0,
                        msg=f"Step {step}, rank {rank}, param {i}: mismatch",
                    )

    def test_multi_step_2gpu(self) -> None:
        """Multi-step training with 2 GPUs matches the reference."""
        self._run_multi_step(world_size=2)

    def test_multi_step_4gpu(self) -> None:
        """Multi-step training with 4 GPUs matches the reference."""
        if torch.cuda.device_count() < 4:
            self.skipTest("Need at least 4 GPUs")
        self._run_multi_step(world_size=4)

    def test_padding_multi_step(self) -> None:
        """Parameters not evenly divisible by world_size still work correctly."""
        self._run_multi_step(world_size=2, hidden_dim=13, num_layers=2)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    unittest.main()
