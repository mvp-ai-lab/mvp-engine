"""Pydantic v2 schemas for the mvp-engine configuration."""

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvp_engine.kit.runtime.trace import TraceHookConfig
from mvp_engine.utils.storage import BindPath, PathConfig
from mvp_engine.utils.storage.urls import is_remote


class BaseLogConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid")

    interval: int = Field(20, ge=1)
    backends: list[Literal["terminal", "file", "wandb"]] = ["terminal", "file"]
    timer_window_size: int = Field(100, ge=1)


class BaseHooksConfig(BaseModel):
    """Runtime Hook options shared by every Engine."""

    model_config = ConfigDict(frozen=False)

    trace: TraceHookConfig = Field(default_factory=TraceHookConfig)


class BaseProjectConfig(BaseModel):
    """Project output settings.

    ``name`` is the experiment id used as a single path segment under the local root::

        {local_root}/{name}/{run_id}/...
    """

    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = "mvp-engine"
    root: PathConfig = "./outputs"

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Require a non-empty single path segment for experiment layout."""
        name = value.strip().strip("/")
        if not name:
            raise ValueError("`project.name` must be a non-empty experiment id.")
        if name in {".", ".."}:
            raise ValueError("`project.name` must not be '.' or '..'.")
        if "/" in name or "\\" in name:
            raise ValueError("`project.name` must be a single path segment (no '/' or '\\\\').")
        return name

    @field_validator("root", mode="before")
    @classmethod
    def validate_root(cls, value: object) -> str | BindPath:
        """Accept a plain path string or a BindPath mapping."""
        parsed = BindPath.parse(value)
        if isinstance(parsed, str) and is_remote(parsed):
            raise ValueError("`project.root` remote URLs require a BindPath with an explicit local path.")
        if isinstance(parsed, BindPath) and parsed.sync_direction == "pull":
            raise ValueError("`project.root` BindPath should use sync_direction 'push' or 'both'.")
        return parsed

    @property
    def local_root(self) -> str:
        """Local filesystem root for experiment outputs."""
        if isinstance(self.root, BindPath):
            if not self.root.local:
                raise ValueError("`project.root` BindPath requires `local` for output root.")
            return self.root.local
        return self.root

    @property
    def remote_root(self) -> str | None:
        """Optional remote mirror root when ``root`` is a BindPath."""
        if isinstance(self.root, BindPath):
            return self.root.remote
        return None


class BaseRuntimeInfo(BaseModel):
    model_config = ConfigDict(frozen=False)

    git_info: str = ""
    run_id: str = ""
    output_dir: str = ""
    world_size: int = 1
    hostname: str = ""
    python_version: str = ""
    torch_version: str = ""


class BaseMeshConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    replicate: int = 1
    shard: int = 8
    context: int = 1
    tensor: int = 1

    @field_validator("replicate", "shard", "context", "tensor")
    @classmethod
    def validate_mesh_dim(cls, v: int) -> int:
        if v == 0 or v < -1:
            raise ValueError("Mesh dimensions must be >= 1 or exactly -1")
        return v


class BaseDataParallelConfig(BaseModel):
    """Top-level DP plan semantics plus backend/provider argument buckets.

    Fields are split into three tiers:
    - top-level fields: core runtime/plan semantics;
    - ``*_backend_args``: kwargs whose keys must match the PyTorch backend API;
    - ``additional_args``: opaque mapping passed verbatim to the plan provider
      for recipe/model scheme selection, never forwarded to the PyTorch runtime.
    """

    model_config = ConfigDict(frozen=False)

    gradient_reduction: Literal["mean", "sum"] = "mean"
    reduce_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    gradient_reduction_interval: Literal["auto", "window"] | int = "auto"
    prefetch: bool = False
    ddp_backend_args: dict[str, Any] = Field(default_factory=dict)
    fsdp_backend_args: dict[str, Any] = Field(default_factory=dict)
    additional_args: dict[str, Any] = Field(default_factory=dict)


class BaseTensorParallelConfig(BaseModel):
    """Top-level TP plan semantics plus provider argument bucket.

    TP exposes no PyTorch backend kwarg surface, so only top-level fields and
    ``additional_args`` (provider-facing) are present. Recipe-owned
    ``TPAction.sequence_dim`` defaults to 1 when sequence parallel is enabled.
    """

    model_config = ConfigDict(frozen=False)

    sequence_parallel: bool = False
    additional_args: dict[str, Any] = Field(default_factory=dict)


class BaseContextParallelConfig(BaseModel):
    """Top-level CP plan semantics plus provider argument bucket.

    CP exposes no PyTorch backend kwarg surface, so only top-level fields and
    ``additional_args`` (provider-facing) are present.
    """

    model_config = ConfigDict(frozen=False)

    implementation: Literal["ulysses", "ring", "usp"] = "ulysses"
    attn_implementation: Literal["sdpa", "flash_attention_2"] = "flash_attention_2"
    additional_args: dict[str, Any] = Field(default_factory=dict)


class BaseParallelConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    mesh: BaseMeshConfig = Field(default_factory=BaseMeshConfig)
    data_parallel: BaseDataParallelConfig = Field(default_factory=BaseDataParallelConfig)
    tensor_parallel: BaseTensorParallelConfig = Field(default_factory=BaseTensorParallelConfig)
    context_parallel: BaseContextParallelConfig = Field(default_factory=BaseContextParallelConfig)


class BaseOptimConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    lr: float = 1e-3
    weight_decay: float = 0.05
    gradient_accumulation_steps: int = 1
    global_batch_size: int | None = Field(None, ge=1)
    mixed_precision: Literal["fp32", "bf16"] = "bf16"
    warmup_ratio: float = Field(0.1, ge=0.0, le=1.0)
    clip_grad_norm: Optional[float] = 5.0

    @field_validator("gradient_accumulation_steps")
    @classmethod
    def validate_gradient_accumulation_steps(cls, value: int) -> int:
        """Allow a positive accumulation count or ``-1`` for later resolution."""
        if value == 0 or value < -1:
            raise ValueError("`optim.gradient_accumulation_steps` must be positive or exactly -1.")
        return value


class LLMOptimConfig(BaseOptimConfig):
    """Default optimizer and scheduler contract for causal-LM engines."""

    optimizer: str = "AdamW"
    parameter_group_policy: Literal["all", "weight_decay_except_bias_norm"] = "all"
    adam_beta1: float = Field(0.9, ge=0.0, lt=1.0)
    adam_beta2: float = Field(0.999, ge=0.0, lt=1.0)
    adam_epsilon: float = Field(1.0e-8, gt=0.0)
    lr_scheduler: str = "cosine"
    warmup_steps: int | None = Field(None, ge=0)
    min_lr_rate: float | None = Field(None, ge=0.0, le=1.0)

    def resolve_warmup_steps(self, total_steps: int) -> int:
        """Return explicit warmup steps or derive them from the configured ratio."""
        if self.warmup_steps is not None:
            return self.warmup_steps
        return math.ceil(total_steps * self.warmup_ratio)


class BaseCheckpointConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    keep_n: int = Field(5, ge=1)
    interval: int = Field(5000, ge=1)
    hf_enable: bool = False


class BaseLoopConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    policy: Literal["iter", "epoch"] = "iter"
    total_steps: int | None = 10000
    total_epochs: int | None = Field(None, ge=1)

    @field_validator("total_steps")
    @classmethod
    def validate_total_steps(cls, value: int | None) -> int | None:
        """Allow a positive step count, null, or ``-1`` for later resolution."""
        if value is not None and (value == 0 or value < -1):
            raise ValueError("`loop.total_steps` must be positive, null, or exactly -1.")
        return value


class BaseEngineConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    dev_mode: bool = False
    engine: str = "Engine"
    seed: int = 42
    deterministic: bool = False
    resume: str | None = None
    project: BaseProjectConfig = Field(default_factory=BaseProjectConfig)
    runtime: BaseRuntimeInfo = Field(default_factory=BaseRuntimeInfo)
    log: BaseLogConfig = Field(default_factory=BaseLogConfig)
    hooks: BaseHooksConfig = Field(default_factory=BaseHooksConfig)
    parallel: BaseParallelConfig = Field(default_factory=BaseParallelConfig)
    optim: BaseOptimConfig = Field(default_factory=BaseOptimConfig)
    loop: BaseLoopConfig = Field(default_factory=BaseLoopConfig)
    checkpoint: BaseCheckpointConfig = Field(default_factory=BaseCheckpointConfig)
