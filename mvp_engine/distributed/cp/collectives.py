"""Context-parallel all-to-all and autograd collective primitives."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from ..utils import get_world_size


class SeqAllToAll4D(torch.autograd.Function):
    """Autograd-aware all-to-all for ``[batch, sequence, heads, head_dim]`` tensors."""

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup | None,
        value: torch.Tensor,
        scatter_dim: int,
        gather_dim: int,
        use_sync: bool = False,
    ) -> torch.Tensor:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.use_sync = use_sync
        return all_to_all_4d(
            value,
            scatter_dim=scatter_dim,
            gather_dim=gather_dim,
            group=group,
            use_sync=use_sync,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[None, torch.Tensor, None, None, None]:
        grad_input = SeqAllToAll4D.apply(
            ctx.group,
            grad_output,
            ctx.gather_dim,
            ctx.scatter_dim,
            ctx.use_sync,
        )
        return None, grad_input, None, None, None


def _maybe_sync(value: torch.Tensor, use_sync: bool) -> None:
    if use_sync and value.device.type == "cuda":
        torch.cuda.synchronize(value.device)
    elif use_sync and value.device.type == "npu":
        torch.npu.synchronize(value.device)


def _scatter_heads_gather_sequence(
    value: torch.Tensor,
    world_size: int,
    *,
    group: dist.ProcessGroup | None,
    use_sync: bool,
) -> torch.Tensor:
    batch, local_seq_len, heads, head_dim = value.shape
    if heads % world_size != 0:
        raise ValueError(f"Ulysses requires heads ({heads}) to be divisible by context size ({world_size}).")

    local_heads = heads // world_size
    send = value.reshape(batch, local_seq_len, world_size, local_heads, head_dim)
    send = send.permute(2, 1, 0, 3, 4).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    _maybe_sync(value, use_sync)

    global_seq_len = local_seq_len * world_size
    return recv.reshape(global_seq_len, batch, local_heads, head_dim).permute(1, 0, 2, 3).contiguous()


def _scatter_sequence_gather_heads(
    value: torch.Tensor,
    world_size: int,
    *,
    group: dist.ProcessGroup | None,
    use_sync: bool,
) -> torch.Tensor:
    batch, global_seq_len, local_heads, head_dim = value.shape
    if global_seq_len % world_size != 0:
        raise ValueError(
            f"Ulysses requires sequence length ({global_seq_len}) to be divisible by context size ({world_size})."
        )

    local_seq_len = global_seq_len // world_size
    heads = local_heads * world_size
    send = value.reshape(batch, world_size, local_seq_len, local_heads, head_dim)
    send = send.permute(1, 3, 2, 0, 4).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    _maybe_sync(value, use_sync)

    return recv.reshape(heads, local_seq_len, batch, head_dim).permute(2, 1, 0, 3).contiguous()


def all_to_all_4d(
    value: torch.Tensor,
    *,
    scatter_dim: int,
    gather_dim: int,
    group: dist.ProcessGroup | None,
    use_sync: bool = False,
) -> torch.Tensor:
    """Reshard a 4D sequence/head tensor between Ulysses sequence and head layouts."""
    if value.ndim != 4:
        raise ValueError(f"Ulysses all-to-all expects a 4D tensor, got shape {tuple(value.shape)}.")

    world_size = get_world_size(group)
    if world_size == 1:
        return value.contiguous()

    if scatter_dim == 2 and gather_dim == 1:
        return _scatter_heads_gather_sequence(value, world_size, group=group, use_sync=use_sync)
    if scatter_dim == 1 and gather_dim == 2:
        return _scatter_sequence_gather_heads(value, world_size, group=group, use_sync=use_sync)
    raise ValueError("Ulysses all-to-all supports only scatter/gather dim pairs (2, 1) and (1, 2).")


__all__ = ["SeqAllToAll4D", "all_to_all_4d"]

