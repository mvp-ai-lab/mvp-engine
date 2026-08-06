"""Reusable token-normed loss accounting."""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mvp_engine.distributed import ParallelMesh

from .loss import LossGuard


@dataclass(frozen=True)
class TokenLossStats:
    """Reduced accumulation-window token loss statistics."""

    global_input_token_count: int
    global_loss_token_count: int
    global_loss_sum: float


class TokenNormedLossGuard(LossGuard):
    """Detect spikes from token-normed loss sums and valid token counts."""

    def __init__(
        self,
        *,
        spike_multiplier: float | None,
        window_size: int,
        min_history: int,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        """Initialize the token-normed loss spike detector."""
        super().__init__(
            spike_multiplier=spike_multiplier,
            window_size=window_size,
            min_history=min_history,
        )
        self.group = group

    def check(
        self,
        loss_sum: torch.Tensor | float,
        token_count: int,
        *,
        step: int,
        device: torch.device,
    ) -> bool:
        """Return whether the current token-normed micro-batch loss should be skipped."""
        if self.spike_multiplier is None:
            return False

        loss_sum = self._as_tensor(loss_sum, device=device)
        token_count = torch.tensor(token_count, device=device, dtype=torch.int64)
        if self.group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=self.group)
            dist.all_reduce(token_count, op=dist.ReduceOp.SUM, group=self.group)

        global_token_count = int(token_count.item())
        if global_token_count <= 0:
            return False

        return super().check(
            loss_sum / token_count,
            step=step,
            token_count=global_token_count,
        )

    @staticmethod
    def _as_tensor(value: torch.Tensor | float, *, device: torch.device) -> torch.Tensor:
        """Convert a rank-local token-normed loss sum into float32."""
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=device, dtype=torch.float32)
        return torch.tensor(float(value), device=device, dtype=torch.float32)


def _statistics_group(parallel_mesh: ParallelMesh) -> dist.ProcessGroup | None:
    """Return the group that owns distinct token statistics."""
    dim_names = tuple(name for name in parallel_mesh.dim_names if name != "tensor" and parallel_mesh.dim_size(name) > 1)
    if not dim_names:
        return None
    mesh = parallel_mesh.device_mesh[dim_names[0]]
    if len(dim_names) > 1:
        mesh = parallel_mesh.device_mesh[dim_names]._flatten("_".join(dim_names))
    return mesh.get_group()


class TokenNormedLossKit:
    """Track one token-normed gradient-accumulation window."""

    def __init__(
        self,
        *,
        device: torch.device,
        parallel_mesh: ParallelMesh,
        spike_multiplier: float | None = None,
        spike_window_size: int = 8,
        spike_min_history: int = 3,
    ) -> None:
        """Create an empty token-normed window for SUM-reduced DP gradients.

        The loss spike guard is always constructed; it is a no-op when
        ``spike_multiplier`` is ``None``.
        """
        self.device = device
        self.parallel_mesh = parallel_mesh
        self.stats_group = _statistics_group(parallel_mesh)
        self.loss_guard = TokenNormedLossGuard(
            spike_multiplier=spike_multiplier,
            window_size=spike_window_size,
            min_history=spike_min_history,
            group=self.stats_group,
        )
        self.reset()

    def guard_loss(
        self,
        loss_sum: torch.Tensor | float,
        loss_token_count: int,
        *,
        step: int = 0,
    ) -> bool:
        """Return whether the token-normed loss sum should participate in backward."""
        return not self.loss_guard.check(
            loss_sum,
            int(loss_token_count),
            step=step,
            device=self.device,
        )

    def accumulate_microbatch(
        self,
        *,
        loss_sum: torch.Tensor,
        loss_token_count: int,
        input_token_count: int,
    ) -> torch.Tensor:
        """Accumulate one micro-batch and return its unnormalized loss sum."""
        if loss_token_count < 0 or input_token_count < 0:
            raise ValueError("Token counts must be non-negative.")
        if loss_token_count > input_token_count:
            raise ValueError("loss_token_count must not exceed input_token_count.")

        self._input_token_count += input_token_count
        self._loss_token_count += loss_token_count
        self._loss_sum += loss_sum.detach().to(device=self.device, dtype=torch.float32)
        return loss_sum

    def reduce_window(self) -> TokenLossStats:
        """Reduce local window stats across distributed ranks."""
        token_values = torch.tensor(
            [self._input_token_count, self._loss_token_count],
            device=self.device,
            dtype=torch.int64,
        )
        loss_sum = self._loss_sum.clone()
        if self.stats_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(token_values, op=dist.ReduceOp.SUM, group=self.stats_group)
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=self.stats_group)

        global_loss_token_count = int(token_values[1].item())
        if global_loss_token_count <= 0:
            raise ValueError("Accumulation window must contain at least one supervised token.")
        global_input_token_count = int(token_values[0].item())
        if global_loss_token_count > global_input_token_count:
            raise ValueError("Reduced loss token count must not exceed input token count.")
        if not bool(torch.isfinite(loss_sum).item()):
            raise ValueError("Reduced token loss sum must be finite.")

        return TokenLossStats(
            global_input_token_count=global_input_token_count,
            global_loss_token_count=global_loss_token_count,
            global_loss_sum=float(loss_sum.item()),
        )

    def rescale_grads(self, parameters: Iterable[torch.nn.Parameter], stats: TokenLossStats) -> None:
        """Apply final token-normed scaling to accumulated gradients."""
        gradient_scale = 1 / stats.global_loss_token_count
        with torch.no_grad():
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_scale)

    def reset(self) -> None:
        """Clear all state for a new accumulation window."""
        self._input_token_count = 0
        self._loss_token_count = 0
        self._loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)


def patch_chunked_token_loss(
    model: torch.nn.Module,
    *,
    chunk_size: int = 4096,
    output_cls: type | None = None,
) -> torch.nn.Module:
    """Patch a causal LM forward to compute unreduced fp32 CE loss in logits chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if not hasattr(model, "model"):
        raise ValueError("Chunked token loss patch requires the model to expose `.model`.")
    if not hasattr(model, "lm_head"):
        raise ValueError("Chunked token loss patch requires the model to expose `.lm_head`.")

    if output_cls is None:
        from transformers.modeling_outputs import CausalLMOutputWithPast

        output_cls = CausalLMOutputWithPast

    original_forward = model.forward
    outer_sig = inspect.signature(original_forward)
    inner_sig = inspect.signature(model.model.forward)
    inner_accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in inner_sig.parameters.values())
    inner_param_names = set(inner_sig.parameters)
    output_sig = inspect.signature(output_cls)
    output_param_names = set(output_sig.parameters)
    lm_head_bias = getattr(model.lm_head, "bias", None)

    def forward(self, *args: Any, **kwargs: Any):
        if args:
            bound = outer_sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            forward_kwargs = dict(bound.arguments)
            extra_kwargs = forward_kwargs.pop("kwargs", {})
            forward_kwargs.update(extra_kwargs)
        else:
            forward_kwargs = dict(kwargs)

        labels = forward_kwargs.pop("labels", None)
        shift_labels = forward_kwargs.pop("shift_labels", None)
        logits_to_keep = forward_kwargs.pop("logits_to_keep", 0)
        if not inner_accepts_kwargs:
            forward_kwargs = {name: value for name, value in forward_kwargs.items() if name in inner_param_names}

        outputs = self.model(**forward_kwargs)
        hidden_states = outputs[0]
        logits_slice = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = (
            hidden_states[:, logits_slice, :] if hidden_states.dim() == 3 else hidden_states[logits_slice, :]
        )

        loss = None
        logits = None
        if labels is None:
            logits = self.lm_head(hidden_states)
        else:
            if shift_labels is None:
                shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
            shift_labels = shift_labels.contiguous()
            shift_labels = shift_labels[:, logits_slice] if shift_labels.dim() == 2 else shift_labels[logits_slice]
            flat_hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
            flat_labels = shift_labels.reshape(-1)
            loss_function = getattr(self, "loss_function", None)
            loss_chunks = []
            for start in range(0, flat_hidden_states.size(0), chunk_size):
                end = min(start + chunk_size, flat_hidden_states.size(0))
                chunk_logits = F.linear(flat_hidden_states[start:end], self.lm_head.weight, lm_head_bias).float()
                chunk_labels = flat_labels[start:end]
                chunk_loss = None
                if loss_function is not None:
                    chunk_loss = loss_function(
                        logits=chunk_logits,
                        labels=chunk_labels,
                        vocab_size=chunk_logits.size(-1),
                        shift_labels=chunk_labels,
                    )
                if chunk_loss is None or chunk_loss.ndim == 0:
                    chunk_loss = F.cross_entropy(
                        chunk_logits,
                        chunk_labels,
                        ignore_index=-100,
                        reduction="none",
                    )
                loss_chunks.append(chunk_loss.reshape(-1))
            loss = torch.cat(loss_chunks, dim=0)

        output_kwargs = {
            "loss": loss,
            "logits": logits,
            "past_key_values": getattr(outputs, "past_key_values", None),
            "hidden_states": getattr(outputs, "hidden_states", None),
            "attentions": getattr(outputs, "attentions", None),
            "rope_deltas": getattr(outputs, "rope_deltas", None),
        }
        output_kwargs = {name: value for name, value in output_kwargs.items() if name in output_param_names}
        return output_cls(**output_kwargs)

    forward.__signature__ = outer_sig
    model.forward = MethodType(forward, model)
    return model
