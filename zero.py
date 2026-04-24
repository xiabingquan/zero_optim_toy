from typing import Tuple

import torch

from ddp import DistributedDataParallel


class DistributedOptimizer:
    """Adam optimizer that operates on fp32 shards of the model parameters.

    Each rank holds a 1/N slice of the fp32 master parameters and the
    corresponding Adam states (first and second moments).  Per step the
    optimizer reads the reduced bf16 gradient shard, upcasts to fp32,
    runs Adam, writes the updated shard back to bf16, and triggers an
    all-gather to restore full parameters across all ranks.

    Args:
        ddp: The DistributedDataParallel wrapper for the model.
        lr: Learning rate.
        betas: Coefficients for computing running averages of gradient
            and its square.
        eps: Term added to the denominator for numerical stability.
    """

    def __init__(
        self,
        ddp: DistributedDataParallel,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.ddp = ddp

        # Create fp32 master copy of this rank's parameter shard.
        self.shard_fp32 = torch.nn.Parameter(
            ddp.get_param_shard().clone().float(),
            requires_grad=False,
        )

        self.adam = torch.optim.Adam(
            [self.shard_fp32],
            lr=lr,
            betas=betas,
            eps=eps,
        )

    def step(self) -> None:
        """Run one optimiser step.

        Reads the reduced bf16 gradient shard, upcasts to fp32, runs Adam
        on the fp32 master shard, downcasts back to bf16, writes to the
        param buffer, and all-gathers full params.
        """
        self.shard_fp32.grad = self.ddp.get_grad_shard().float()

        self.adam.step()

        # Downcast fp32 shard -> bf16 and write back to param buffer.
        self.ddp.write_param_shard(self.shard_fp32.data.bfloat16())

        # All-gather to restore full params on every rank.
        self.ddp.sync_params()

    def zero_grad(self) -> None:
        """Zero out the gradient shard."""
        self.ddp.get_grad_shard().zero_()
