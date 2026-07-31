"""Pydantic v2 schemas for the mvp-engine configuration."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BaseLogConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    interval: int = Field(20, ge=1)
    backends: list[Literal["terminal", "file", "wandb"]] = ["terminal", "file"]
    accumulation_size: int | None = Field(None, ge=1)
    timer_window_size: int = Field(100, ge=1)


class BaseProfilerConfig(BaseModel):
    """Optional collection features for a PyTorch-compatible profiler backend."""

    model_config = ConfigDict(frozen=False)

    record_shapes: bool = False
    profile_memory: bool = False
    with_stack: bool = False
    with_flops: bool = False


class BaseTraceConfig(BaseModel):
    """Configuration for finite rank-local profiler capture windows."""

    model_config = ConfigDict(frozen=False)

    enabled: bool = False
    backend: Literal["nsys", "torch_gpu", "msprof", "torch_npu"] = "nsys"
    ranks: list[int] | None = None
    capture_id: str | None = None
    start_step: int = Field(0, ge=0)
    capture_steps: int = Field(0, ge=0)
    discard_initial_capture_steps: int = Field(0, ge=0)
    torch_profiler_args: BaseProfilerConfig = Field(default_factory=BaseProfilerConfig)

    @field_validator("ranks")
    @classmethod
    def validate_ranks(cls, ranks: list[int] | None) -> list[int] | None:
        """Require unique non-negative ranks when capture is not run on every rank."""
        if ranks is None:
            return None
        if not ranks:
            raise ValueError("observability.trace.ranks must be null or contain at least one rank.")
        if any(rank < 0 for rank in ranks):
            raise ValueError("observability.trace.ranks must contain non-negative ranks.")
        if len(set(ranks)) != len(ranks):
            raise ValueError("observability.trace.ranks must not contain duplicates.")
        return ranks

    @model_validator(mode="after")
    def validate_capture_window(self) -> "BaseTraceConfig":
        """Validate the selected finite capture window when trace is enabled."""
        if self.capture_id is not None and not self.capture_id.strip():
            raise ValueError("observability.trace.capture_id must be a non-empty string or null.")
        if not self.enabled:
            return self
        if self.capture_steps <= 0:
            raise ValueError("observability.trace.capture_steps must be positive when trace is enabled.")
        if self.discard_initial_capture_steps >= self.capture_steps:
            raise ValueError("discard_initial_capture_steps must be smaller than capture_steps.")
        return self


class BaseObservabilityConfig(BaseModel):
    """Configuration namespace for optional runtime observation tools."""

    model_config = ConfigDict(frozen=False)

    trace: BaseTraceConfig = Field(default_factory=BaseTraceConfig)


class BaseProjectConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    name: str = "mvp-engine"
    dir: str = "./outputs"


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
    ``additional_args`` (provider-facing) are present.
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
    gradient_accumulation_steps: int = Field(1, ge=1)
    mixed_precision: Literal["fp32", "bf16"] = "bf16"
    warmup_ratio: float = Field(0.1, ge=0.0, le=1.0)
    clip_grad_norm: Optional[float] = 5.0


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
    project: BaseProjectConfig = Field(default_factory=BaseProjectConfig)
    runtime: BaseRuntimeInfo = Field(default_factory=BaseRuntimeInfo)
    log: BaseLogConfig = Field(default_factory=BaseLogConfig)
    observability: BaseObservabilityConfig = Field(default_factory=BaseObservabilityConfig)
    parallel: BaseParallelConfig = Field(default_factory=BaseParallelConfig)
    optim: BaseOptimConfig = Field(default_factory=BaseOptimConfig)
    loop: BaseLoopConfig = Field(default_factory=BaseLoopConfig)
    checkpoint: BaseCheckpointConfig = Field(default_factory=BaseCheckpointConfig)
