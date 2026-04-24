from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from buffer import Buffer


class DistributedDataParallel:
    """Manages parameter and gradient buffers for distributed training.

    Creates two Buffer instances -- one for model parameters (bf16) and one
    for gradients (bf16).  Remaps each parameter's .data to a view inside
    the param buffer and attaches a .main_grad attribute pointing into the
    grad buffer.

    Provides gradient synchronisation (reduce-scatter) and parameter
    synchronisation (all-gather) used by the distributed optimizer.

    Args:
        module: The model whose parameters will be managed.
        rank: Local rank in the distributed group.
        world_size: Total number of ranks.
        process_group: Process group for collective ops.  None uses the
            default group.
        device: Target CUDA device.  Defaults to cuda:<rank>.
    """

    def __init__(
        self,
        module: nn.Module,
        rank: int,
        world_size: int,
        process_group: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ):
        self.module = module
        self.rank = rank
        self.world_size = world_size
        self.process_group = process_group
        self.device = device or torch.device("cuda", rank)

        self.params: List[nn.Parameter] = list(module.parameters())
        if not self.params:
            raise ValueError("Module must have at least one parameter")

        self.param_buffer = Buffer(
            self.params,
            rank,
            world_size,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.grad_buffer = Buffer(
            self.params,
            rank,
            world_size,
            dtype=torch.bfloat16,
            device=self.device,
        )

        self._init_buffers()

    def _init_buffers(self) -> None:
        """Copy parameter values into buffers and remap .data / .main_grad.

        After this method each param.data points into the param buffer and
        each param.main_grad points into the grad buffer.
        """
        param_views = self.param_buffer.get_views()
        grad_views = self.grad_buffer.get_views()

        for param, p_view, g_view in zip(self.params, param_views, grad_views):
            p_view.copy_(param.data)
            param.data = p_view
            param.main_grad = g_view

    def get_grad_shard(self) -> torch.Tensor:
        """Return the local gradient shard after reduce-scatter."""
        return self.grad_buffer.get_local_shard()

    def get_param_shard(self) -> torch.Tensor:
        """Return the local parameter shard."""
        return self.param_buffer.get_local_shard()

    def sync_grads(self) -> None:
        """Copy autograd gradients into the grad buffer and reduce-scatter.

        After this call, each rank's grad_buffer local shard holds the
        summed gradient shard across all ranks.
        """
        for param in self.params:
            if param.grad is not None:
                param.main_grad.copy_(param.grad)
                param.grad = None

        self.grad_buffer.reduce_scatter(self.process_group)

    def sync_params(self) -> None:
        """All-gather parameter shards to restore the full param buffer."""
        self.param_buffer.all_gather(self.process_group)

    def write_param_shard(self, data: torch.Tensor) -> None:
        """Overwrite the local parameter shard with new data."""
        self.param_buffer.get_local_shard().copy_(data)
