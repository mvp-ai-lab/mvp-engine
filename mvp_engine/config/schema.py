"""Pydantic v2 schemas for the mvp-engine configuration."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BaseLogConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    interval: int = Field(20, ge=1)
    backends: list[Literal["terminal", "file", "wandb"]] = ["terminal", "file"]
    accumulation_size: int | None = Field(None, ge=1)
    timer_window_size: int = Field(100, ge=1)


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


class BaseMpPolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid")

    param_dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    reduce_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    output_dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    cast_forward_inputs: bool = True


class BaseFSDP2Config(BaseModel):
    model_config = ConfigDict(frozen=False, extra="allow")

    reshard_after_forward: bool | int | None = True
    offload_policy: bool = False
    mp_policy: BaseMpPolicyConfig = Field(default_factory=BaseMpPolicyConfig)
    high_precision_modules: list[str] = []
    target_classes: list[str] = []


class BaseDDPConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="allow")


class BaseTPConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="allow")

    builtin_sequence_parallel: bool = False


class BaseCPConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="allow")

    implementation: Literal["ulysses", "ring", "usp"] = "ulysses"

    attn_implementation: Literal["sdpa", "flash_attention_2"] = "flash_attention_2"
    grad_sync: bool = True
    grad_bucket_mb: int = Field(128, ge=1)
    grad_reduce_dtype: Literal["same", "float32"] = "float32"
    grad_sync_exclude: list[str] = Field(default_factory=list)


class BaseBackendKwargsConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    tp: BaseTPConfig = Field(default_factory=BaseTPConfig)
    fsdp2: BaseFSDP2Config = Field(default_factory=BaseFSDP2Config)
    ddp: BaseDDPConfig = Field(default_factory=BaseDDPConfig)
    cp: BaseCPConfig = Field(default_factory=BaseCPConfig)


class BaseParallelConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    mesh: BaseMeshConfig = Field(default_factory=BaseMeshConfig)
    backend_kwargs: BaseBackendKwargsConfig = Field(default_factory=BaseBackendKwargsConfig)


class BaseOptimConfig(BaseModel):
    model_config = ConfigDict(frozen=False)

    lr: float = 1e-3
    weight_decay: float = 0.05
    gradient_accumulation_steps: int = Field(1, ge=1)
    mixed_precision: Literal["fp32", "fp16", "bf16"] = "bf16"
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
    parallel: BaseParallelConfig = Field(default_factory=BaseParallelConfig)
    optim: BaseOptimConfig = Field(default_factory=BaseOptimConfig)
    loop: BaseLoopConfig = Field(default_factory=BaseLoopConfig)
    checkpoint: BaseCheckpointConfig = Field(default_factory=BaseCheckpointConfig)
