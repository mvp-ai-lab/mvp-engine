"""Pydantic schema for the Qwen3-VL recipe."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvp_engine.config.schema import BaseEngineConfig, BaseLoopConfig, LLMOptimConfig


class Qwen3VLDataConfig(BaseModel):
    """Dataset and batching options for the Qwen3-VL recipe."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    train_path: str = "./data/mvp-engine-vlm-dev-data/meta.json"
    ref_columns: list[str] = Field(default_factory=lambda: ["images"])
    thinking_mode: bool | None | Literal["non-empty"] = "non-empty"
    packing_selection_strategy: Literal["random", "best_fit"] = "best_fit"
    packing_open_pack_limit: int = Field(8, ge=1)
    packing_buffer_size: int = Field(64, ge=0)
    max_seq_len: int = Field(2048, ge=1)
    batch_size: int = 1
    num_workers: int = Field(0, ge=0)

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, value: int) -> int:
        """Allow a positive micro batch size or ``-1`` for inference."""
        if value == 0 or value < -1:
            raise ValueError("`data.batch_size` must be positive or exactly -1.")
        return value

    @field_validator("thinking_mode", mode="before")
    @classmethod
    def validate_thinking_mode(cls, value: bool | str | None) -> bool | None | Literal["non-empty"]:
        """Normalize string forms of the assistant thinking-block policy."""
        if value is None or isinstance(value, bool):
            return value
        if not isinstance(value, str):
            raise TypeError("`data.thinking_mode` must be a bool, null, or 'non-empty'.")

        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        if normalized in {"none", "null"}:
            return None
        if normalized == "non-empty":
            return "non-empty"
        raise ValueError("`data.thinking_mode` only accepts true, false, null, or 'non-empty'.")


class Qwen3VLGradientCheckpointingConfig(BaseModel):
    """Gradient checkpointing options passed to the Qwen3-VL model."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    use_reentrant: bool = False


class Qwen3VLCompileConfig(BaseModel):
    """Model compile options for the Qwen3-VL recipe."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    backend: str = "inductor"
    mode: str = "default"


class Qwen3VLModelConfig(BaseModel):
    """Model loading, precision compatibility, and freeze-policy options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    pretrained_model_name_or_path: str = "Qwen/Qwen3-VL-8B-Instruct"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "flash_attention_2"
    image_max_pixels: int | None = Field(None, ge=1)
    gradient_checkpointing: Qwen3VLGradientCheckpointingConfig = Field(
        default_factory=Qwen3VLGradientCheckpointingConfig
    )

    # Full-SFT defaults: train vision, projector, and language-model parameters.
    freeze_vit: bool = False
    freeze_projector: bool = False
    freeze_llm: bool = False

    compile: Qwen3VLCompileConfig = Field(default_factory=Qwen3VLCompileConfig)


class Qwen3VLOptimConfig(LLMOptimConfig):
    """Optimizer options extended with Qwen3-VL loss-guard settings."""

    model_config = ConfigDict(frozen=False)

    loss_spike_skip_multiplier: float | None = Field(None, gt=0.0)
    loss_spike_skip_window_size: int = Field(8, ge=1)
    loss_spike_skip_min_history: int = Field(3, ge=1)


class Qwen3VLLoopConfig(BaseLoopConfig):
    """Iteration-loop options for Qwen3-VL training."""

    model_config = ConfigDict(frozen=False)

    total_steps: int | None = -1

    @field_validator("total_steps")
    @classmethod
    def validate_total_steps(cls, value: int | None) -> int | None:
        """Allow a positive step count or ``-1`` for dataset-based inference."""
        if value is not None and (value == 0 or value < -1):
            raise ValueError("`loop.total_steps` must be positive or exactly -1.")
        return value


class Qwen3VLConfig(BaseEngineConfig):
    """Top-level Qwen3-VL recipe config."""

    model_config = ConfigDict(frozen=False, extra="allow")

    data: Qwen3VLDataConfig = Field(default_factory=Qwen3VLDataConfig)
    model: Qwen3VLModelConfig = Field(default_factory=Qwen3VLModelConfig)
    optim: Qwen3VLOptimConfig = Field(default_factory=Qwen3VLOptimConfig)
    loop: Qwen3VLLoopConfig = Field(default_factory=Qwen3VLLoopConfig)
