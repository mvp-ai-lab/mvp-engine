"""Pydantic schema for the Qwen3 text-only recipe."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvp_engine.config.schema import BaseEngineConfig, BaseLoopConfig, LLMOptimConfig
from mvp_engine.kit.runtime import MFUHookConfig, TraceHookConfig


class Qwen3DataConfig(BaseModel):
    """Dataset and batching options for the Qwen3 pretrain stage."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    train_path: str = ""
    text_field: str = "data"
    packing_tail_policy: Literal["drop", "pad"] = "drop"
    packing_isolate_samples: bool = False
    max_seq_len: int = Field(8192, ge=1)
    batch_size: int = 1
    num_workers: int = Field(0, ge=0)

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, value: int) -> int:
        """Allow a positive micro batch size or ``-1`` for inference."""
        if value == 0 or value < -1:
            raise ValueError("`data.batch_size` must be positive or exactly -1.")
        return value


class Qwen3GradientCheckpointingConfig(BaseModel):
    """Gradient checkpointing options passed to the Qwen3 model."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    use_reentrant: bool = False


class Qwen3CompileConfig(BaseModel):
    """torch.compile options for the Qwen3 recipe."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    backend: str = "inductor"
    mode: str = "default"


class Qwen3ModelConfig(BaseModel):
    """Model loading and initialization options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    pretrained_model_name_or_path: str = "Qwen/Qwen3-8B-Base"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "flash_attention_2"
    load_pretrained_model: bool = False
    gradient_checkpointing: Qwen3GradientCheckpointingConfig = Field(default_factory=Qwen3GradientCheckpointingConfig)
    freeze_llm: bool = False
    compile: Qwen3CompileConfig = Field(default_factory=Qwen3CompileConfig)


class Qwen3OptimConfig(LLMOptimConfig):
    """Optimizer options extended with Qwen3 loss-guard settings."""

    model_config = ConfigDict(frozen=False)

    loss_spike_skip_multiplier: float | None = Field(None, gt=0.0)
    loss_spike_skip_window_size: int = Field(8, ge=1)
    loss_spike_skip_min_history: int = Field(3, ge=1)


class Qwen3LoopConfig(BaseLoopConfig):
    """Iteration-loop options for Qwen3 pretrain."""

    model_config = ConfigDict(frozen=False)

    total_steps: int | None = 10000

    @field_validator("total_steps")
    @classmethod
    def validate_total_steps(cls, value: int | None) -> int | None:
        """Allow a positive step count or ``-1`` for dataset-based inference."""
        if value is not None and (value == 0 or value < -1):
            raise ValueError("`loop.total_steps` must be positive or exactly -1.")
        return value


class Qwen3HooksConfig(BaseModel):
    """Runtime hook options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    mfu: MFUHookConfig = Field(default_factory=MFUHookConfig)
    trace: TraceHookConfig = Field(default_factory=TraceHookConfig)


class Qwen3Config(BaseEngineConfig):
    """Top-level Qwen3 recipe config."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    data: Qwen3DataConfig = Field(default_factory=Qwen3DataConfig)
    model: Qwen3ModelConfig = Field(default_factory=Qwen3ModelConfig)
    optim: Qwen3OptimConfig = Field(default_factory=Qwen3OptimConfig)
    loop: Qwen3LoopConfig = Field(default_factory=Qwen3LoopConfig)
    hooks: Qwen3HooksConfig = Field(default_factory=Qwen3HooksConfig)
