"""Aggregate parallel plan, topology, and cross-component validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .mesh import ParallelMesh

if TYPE_CHECKING:
    from ..cp.plan import CPPlan
    from ..dp._ddp_plan import DDPPlan
    from ..dp._fsdp_plan import FSDPPlan
    from ..tp.plan import TPPlan


@dataclass(frozen=True, slots=True)
class _MeshTopology:
    dim_names: tuple[str, ...]
    dim_sizes: tuple[tuple[str, int], ...]
    dp_dims: tuple[str, ...]
    ddp_dims: tuple[str, ...]
    fsdp_dims: tuple[str, ...]
    tp_dims: tuple[str, ...]
    cp_dims: tuple[str, ...]


def _mesh_topology(mesh: ParallelMesh) -> _MeshTopology:
    names = tuple(mesh.dim_names)
    return _MeshTopology(
        names,
        tuple((name, mesh.dim_size(name)) for name in names),
        mesh.dp.dim_names,
        mesh.ddp.dim_names,
        mesh.fsdp.dim_names,
        mesh.tp.dim_names,
        mesh.cp.dim_names,
    )


@dataclass(frozen=True, slots=True)
class ParallelPlan:
    """Frozen aggregate plan; its binding ID is set only by ``parallelize_model``."""

    mesh: ParallelMesh
    dp: "DDPPlan | FSDPPlan"
    tp: "TPPlan | None" = None
    cp: "CPPlan | None" = None
    binding_id: str = field(default="", init=False)
    _topology: _MeshTopology = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_component_types(self)
        object.__setattr__(self, "_topology", _mesh_topology(self.mesh))
        self.validate()

    @property
    def data_parallel_backend(self) -> Literal["ddp", "fsdp2"]:
        """The semantic checkpoint and application backend selected by the DP plan."""
        from ..dp._ddp_plan import DDPPlan
        from ..dp._fsdp_plan import FSDPPlan

        if isinstance(self.dp, DDPPlan):
            return "ddp"
        if isinstance(self.dp, FSDPPlan):
            return "fsdp2"
        raise TypeError("dp must be a supported data-parallel component plan.")

    def validate(self) -> None:
        """Validate topology ownership and cross-component consistency."""
        _validate_component_types(self)
        if _mesh_topology(self.mesh) != self._topology:
            raise ValueError("ParallelMesh topology or role mapping changed after plan construction.")
        sizes = dict(self._topology.dim_sizes)
        active = {name for name, size in sizes.items() if size > 1}
        data_dims = set(self._topology.dp_dims)
        tensor_dims = set(self._topology.tp_dims)
        context_dims = set(self._topology.cp_dims)
        canonical = {
            "dp": ("replicate", "shard"),
            "ddp": ("replicate",),
            "fsdp": ("replicate", "shard"),
            "tp": ("tensor",),
            "cp": ("context",),
        }
        actual = {
            "dp": self._topology.dp_dims,
            "ddp": self._topology.ddp_dims,
            "fsdp": self._topology.fsdp_dims,
            "tp": self._topology.tp_dims,
            "cp": self._topology.cp_dims,
        }
        invalid = [
            name
            for name, dims in actual.items()
            if dims != tuple(dim for dim in canonical[name] if dim in self._topology.dim_names)
        ]
        if invalid:
            raise ValueError(f"Invalid ParallelMesh.role_dims for canonical ownership: {invalid}.")
        unknown = active.difference({"replicate", "shard", "tensor", "context"})
        if unknown:
            raise ValueError(f"Unknown active mesh dimensions cannot be folded into DP: {sorted(unknown)}.")
        if (
            data_dims.intersection(tensor_dims)
            or data_dims.intersection(context_dims)
            or tensor_dims.intersection(context_dims)
        ):
            raise ValueError("ParallelMesh role dimensions for DP, TP, and CP must be orthogonal.")
        fsdp_extra = set(self._topology.fsdp_dims).difference(self._topology.ddp_dims).intersection(active)
        if self.data_parallel_backend == "ddp":
            ddp_dims = set(self._topology.ddp_dims)
            if len(ddp_dims) != 1 or "shard" in ddp_dims:
                raise ValueError("DDPPlan requires one canonical non-shard DDP role dimension.")
            if sizes.get("shard", 1) > 1 or fsdp_extra or data_dims.difference(ddp_dims).intersection(active):
                raise ValueError("DDPPlan cannot consume an active shard or FSDP-only mesh dimension.")
        elif not fsdp_extra:
            raise ValueError("FSDPPlan requires an active FSDP-only mesh dimension.")
        if bool(tensor_dims.intersection(active)) != (self.tp is not None):
            raise ValueError("An active tensor role requires exactly one TPPlan.")
        if bool(context_dims.intersection(active)) != (self.cp is not None):
            raise ValueError("An active context role requires exactly one CPPlan.")
        consumed = data_dims | (tensor_dims if self.tp is not None else set())
        consumed |= context_dims if self.cp is not None else set()
        unconsumed = active.difference(consumed)
        if unconsumed:
            raise ValueError(f"Active mesh dimensions have no consuming component: {sorted(unconsumed)}.")
        _validate_cp_tp_composition(self.cp, self.tp)


def _validate_component_types(plan: ParallelPlan) -> None:
    from ..cp.plan import CPPlan
    from ..dp._ddp_plan import DDPPlan
    from ..dp._fsdp_plan import FSDPPlan
    from ..tp.plan import TPPlan

    if not isinstance(plan.dp, (DDPPlan, FSDPPlan)):
        raise TypeError("ParallelPlan.dp must be a genuine DDPPlan or FSDPPlan.")
    if plan.tp is not None and not isinstance(plan.tp, TPPlan):
        raise TypeError("ParallelPlan.tp must be a genuine TPPlan or None.")
    if plan.cp is not None and not isinstance(plan.cp, CPPlan):
        raise TypeError("ParallelPlan.cp must be a genuine CPPlan or None.")


def _validate_cp_tp_composition(context_plan: "CPPlan | None", tensor_plan: "TPPlan | None") -> None:
    if context_plan is None or tensor_plan is None:
        return
    cp_layouts = {id(module): rule.action.qkv_layout for rule in context_plan.rules for module in rule.selector.modules}
    for rule in tensor_plan.rules:
        has_sequence = any(placement.style == "sequence" for placement in rule.action.placements)
        if not has_sequence:
            continue
        qkv_layouts = [cp_layouts[id(module)] for module in rule.selector.modules if id(module) in cp_layouts]
        if not qkv_layouts:
            continue
        if not -4 <= rule.action.sequence_dim < 4:
            raise ValueError(
                "CP QKV tensors are 4D, so TP sequence placement dimension must be between -4 and 3, "
                f"not {rule.action.sequence_dim}."
            )
        sequence_dim = rule.action.sequence_dim % 4
        for qkv_layout in qkv_layouts:
            if qkv_layout == "BHSD":
                raise ValueError(
                    "CP BHSD output cannot feed TP sequence placement "
                    f"on dimension {rule.action.sequence_dim}; use BSHD for CP -> TP composition."
                )
            if qkv_layout == "BSHD" and sequence_dim != 1:
                raise ValueError(
                    "CP BSHD output requires TP sequence placement on dimension 1 "
                    f"(or equivalent negative dimension), not {rule.action.sequence_dim}."
                )


__all__ = ["ParallelPlan"]
