"""Pydantic schema for the minimal VLM recipe."""

from pydantic import BaseModel, ConfigDict, Field

from mvp_engine.config.schema import BaseEngineConfig


class MinimalVLMDataConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid")

    train_path: str | None = "./data/minimal_vlm/demo.parquet"
    max_seq_len: int = Field(2048, ge=1)
    batch_size: int = Field(1, ge=1)
    num_workers: int = Field(0, ge=0)


class MinimalVLMModelConfig(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid")

    pretrained_model_name_or_path: str = "Qwen/Qwen3-VL-2B-Instruct"


class MinimalVLMConfig(BaseEngineConfig):
    model_config = ConfigDict(frozen=False, extra="allow")

    data: MinimalVLMDataConfig = Field(default_factory=MinimalVLMDataConfig)
    model: MinimalVLMModelConfig = Field(default_factory=MinimalVLMModelConfig)
