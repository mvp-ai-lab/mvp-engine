"""Pydantic schema for the kingllm text-only recipe."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mvp_engine.config.schema import (
    BaseCheckpointConfig,
    BaseEngineConfig,
    BaseLoopConfig,
    LLMOptimConfig,
)
from mvp_engine.kit.runtime import (
    AcceleratorMemoryHookConfig,
    MFUHookConfig,
    PeriodicMemoryCleanupHookConfig,
    StepEarlyStopHookConfig,
    TraceHookConfig,
)
from mvp_engine.utils.storage import BindPath, PathConfig, StorageSyncHookConfig


class KingllmDataSourceConfig(BaseModel):
    """One raw-row source in a KingLLM training mixture."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str
    path: PathConfig
    dataset_source: Literal["lance"] = "lance"
    shuffle_mode: str = "global"
    resample: bool = True
    sample_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    sample_seed: int | None = None
    weight: int = Field(1, gt=0)
    include_ids_file: PathConfig | None = None
    exclude_ids_file: PathConfig | None = None
    id_field: str = "id"

    @field_validator("path", mode="before")
    @classmethod
    def validate_path(cls, value: object) -> str | BindPath:
        """Normalize one child source path."""
        parsed = BindPath.parse(value)
        if isinstance(parsed, BindPath) and parsed.sync_direction == "push":
            raise ValueError("Mixed-source BindPath must use sync_direction 'pull' or 'both'.")
        return parsed

    @field_validator("include_ids_file", "exclude_ids_file", mode="before")
    @classmethod
    def validate_ids_file(cls, value: object) -> str | BindPath | None:
        """Normalize optional child ID file paths."""
        parsed = BindPath.parse(value, allow_none=True)
        if isinstance(parsed, BindPath) and parsed.sync_direction == "push":
            raise ValueError("ID-file BindPath must use sync_direction 'pull' or 'both'.")
        return parsed

    @field_validator("name", "dataset_source", "shuffle_mode", "id_field")
    @classmethod
    def validate_non_empty_option(cls, value: str) -> str:
        """Normalize required child source names and options."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Mixed-source names and options must not be empty.")
        return normalized

    @model_validator(mode="after")
    def validate_sampling(self) -> "KingllmDataSourceConfig":
        """Require a deterministic seed for source sampling."""
        if self.sample_fraction is not None and self.sample_fraction < 1 and self.sample_seed is None:
            raise ValueError("`sample_seed` is required when `sample_fraction` is below 1.")
        return self


class KingllmPostMixShuffleConfig(BaseModel):
    """Bounded buffer shuffle of complete packs after mix/tokenize/pack."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    buffer_size: int = Field(10000, gt=0)
    initial: int | None = Field(default=None, gt=0)
    seed: int | None = None


class KingllmDataConfig(BaseModel):
    """Dataset and batching options for the kingllm pretrain stage."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    text_field: str = "data"
    packing_tail_policy: Literal["drop", "pad"] = "drop"
    packing_isolate_samples: bool = False
    max_seq_len: int = Field(8192, ge=1)
    batch_size: int = 1
    num_workers: int = Field(0, ge=0)
    sources: list[KingllmDataSourceConfig] = Field(min_length=1)
    mix_strategy: Literal["concat", "round_robin", "weighted_round_robin", "random", "weighted_random"] = (
        "weighted_random"
    )
    post_mix_shuffle: KingllmPostMixShuffleConfig = Field(default_factory=KingllmPostMixShuffleConfig)

    @field_validator("text_field")
    @classmethod
    def validate_non_empty_data_option(cls, value: str) -> str:
        """Reject an empty source text field."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Data text field must not be empty.")
        return normalized

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, value: int) -> int:
        """Allow a positive micro batch size or ``-1`` for inference."""
        if value == 0 or value < -1:
            raise ValueError("`data.batch_size` must be positive or exactly -1.")
        return value

    @model_validator(mode="after")
    def validate_sources(self) -> "KingllmDataConfig":
        """Require unique sources and a reachable concat order."""
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError("`data.sources[*].name` must be unique.")
        if len(self.sources) > 1 and self.mix_strategy == "concat":
            resampled_non_final = [source.name for source in self.sources[:-1] if source.resample]
            if resampled_non_final:
                raise ValueError(
                    "`concat` requires every non-final mixed source to use `resample=false`; "
                    f"otherwise later sources are unreachable: {resampled_non_final}."
                )
        return self


class KingllmEvaluationConfig(BaseModel):
    """Scheduling and named data pipelines for KingLLM evaluation."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    interval_steps: int = Field(1000, gt=0)
    run_at_start: bool = False
    run_at_end: bool = True
    datasets: dict[str, KingllmDataConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_datasets(self) -> "KingllmEvaluationConfig":
        """Require finite, unshuffled single-source named evaluation datasets."""
        if self.enabled and not self.datasets:
            raise ValueError("`evaluation.datasets` must not be empty when evaluation is enabled.")
        for name, data in self.datasets.items():
            normalized_name = name.strip()
            if name != normalized_name or not normalized_name or "/" in normalized_name or "\\" in normalized_name:
                raise ValueError(
                    "Evaluation dataset names must be trimmed, non-empty, and must not contain path separators."
                )
            if len(data.sources) != 1:
                raise ValueError(f"Evaluation dataset {name!r} must configure exactly one source.")
            source = data.sources[0]
            if source.resample:
                raise ValueError(f"Evaluation dataset {name!r} must use `resample=false`.")
            if source.shuffle_mode != "none":
                raise ValueError(f"Evaluation dataset {name!r} must use `shuffle_mode=none`.")
            if data.post_mix_shuffle.enabled:
                raise ValueError(f"Evaluation dataset {name!r} must disable post-mix shuffle.")
            if data.packing_tail_policy != "pad":
                raise ValueError(f"Evaluation dataset {name!r} must use `packing_tail_policy=pad`.")
            if data.batch_size <= 0:
                raise ValueError(f"Evaluation dataset {name!r} must use a positive batch size.")
        return self


class KingllmGradientCheckpointingConfig(BaseModel):
    """Gradient checkpointing options passed to the kingllm model."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    use_reentrant: bool = False


class KingllmCompileConfig(BaseModel):
    """torch.compile options for the kingllm recipe."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    backend: str = "inductor"
    mode: str = "default"


class KingllmModelConfig(BaseModel):
    """Model loading and initialization options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    pretrained_model_name_or_path: PathConfig = "Qwen/Qwen3-8B-Base"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "flash_attention_2"
    load_pretrained_model: bool = False
    gradient_checkpointing: KingllmGradientCheckpointingConfig = Field(
        default_factory=KingllmGradientCheckpointingConfig
    )
    freeze_llm: bool = False
    compile: KingllmCompileConfig = Field(default_factory=KingllmCompileConfig)

    @field_validator("pretrained_model_name_or_path", mode="before")
    @classmethod
    def validate_pretrained_model_name_or_path(cls, value: object) -> str | BindPath:
        """Normalize the model name, local path, or BindPath binding."""
        parsed = BindPath.parse(value)
        if isinstance(parsed, BindPath) and parsed.sync_direction == "push":
            raise ValueError("`model.pretrained_model_name_or_path` BindPath must use sync_direction 'pull' or 'both'.")
        return parsed


class KingllmCheckpointConfig(BaseCheckpointConfig):
    """Temporary CheckpointManager options for KingLLM."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    keep_n: int = 2
    async_save: bool = False
    storage_root: str | None = None
    hf_export_objects: list[
        Literal[
            "model.config",
            "model.generation_config",
            "tokenizer",
            "processor",
        ]
    ] = Field(
        default_factory=lambda: [
            "model.config",
            "model.generation_config",
            "tokenizer",
        ]
    )

    @field_validator("keep_n")
    @classmethod
    def validate_keep_n(cls, value: int) -> int:
        """Allow positive retention or ``-1`` to keep every checkpoint."""
        if value == -1 or value > 0:
            return value
        raise ValueError("`checkpoint.keep_n` must be positive or exactly -1.")

    @field_validator("storage_root")
    @classmethod
    def validate_storage_root(cls, value: str | None) -> str | None:
        """Normalize the optional local or remote checkpoint root."""
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class KingllmOptimConfig(LLMOptimConfig):
    """Optimizer and scheduler options for kingllm training."""

    model_config = ConfigDict(frozen=False)

    adam_beta2: float = Field(0.95, ge=0.0, lt=1.0)
    lr_scheduler: Literal["cosine", "cosine_with_min_lr"] = "cosine_with_min_lr"
    min_lr_rate: float | None = Field(0.1, ge=0.0, le=1.0)
    loss_spike_skip_multiplier: float | None = Field(None, gt=0.0)
    loss_spike_skip_window_size: int = Field(8, ge=1)
    loss_spike_skip_min_history: int = Field(3, ge=1)


class KingllmLoopConfig(BaseLoopConfig):
    """Iteration-loop options for kingllm pretrain."""

    model_config = ConfigDict(frozen=False)

    total_steps: int | None = 10000

    @field_validator("total_steps")
    @classmethod
    def validate_total_steps(cls, value: int | None) -> int | None:
        """Allow a positive step count or ``-1`` for dataset-based inference."""
        if value is not None and (value == 0 or value < -1):
            raise ValueError("`loop.total_steps` must be positive or exactly -1.")
        return value


class KingllmHooksConfig(BaseModel):
    """Reusable engine hook options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    storage_sync: StorageSyncHookConfig = Field(default_factory=StorageSyncHookConfig)
    memory: AcceleratorMemoryHookConfig = Field(default_factory=AcceleratorMemoryHookConfig)
    gc: PeriodicMemoryCleanupHookConfig = Field(default_factory=PeriodicMemoryCleanupHookConfig)
    early_stop: StepEarlyStopHookConfig = Field(default_factory=StepEarlyStopHookConfig)
    mfu: MFUHookConfig = Field(default_factory=MFUHookConfig)
    trace: TraceHookConfig = Field(default_factory=TraceHookConfig)


class KingllmConfig(BaseEngineConfig):
    """Top-level kingllm recipe config."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    data: KingllmDataConfig = Field(default_factory=KingllmDataConfig)
    evaluation: KingllmEvaluationConfig = Field(default_factory=KingllmEvaluationConfig)
    checkpoint: KingllmCheckpointConfig = Field(default_factory=KingllmCheckpointConfig)
    model: KingllmModelConfig = Field(default_factory=KingllmModelConfig)
    optim: KingllmOptimConfig = Field(default_factory=KingllmOptimConfig)
    loop: KingllmLoopConfig = Field(default_factory=KingllmLoopConfig)
    hooks: KingllmHooksConfig = Field(default_factory=KingllmHooksConfig)
