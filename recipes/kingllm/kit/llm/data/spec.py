"""Recipe-local KingLLM data specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mvp_engine.kit.llm.data import LLMDistributionSpec, LLMPackingSpec, LLMSampleSpec


@dataclass(frozen=True, slots=True)
class KingllmRawSourceSpec:
    """One raw-row source participating in KingLLM mixed training."""

    name: str
    path: str
    seed: int = 42
    dataset_source: Literal["lance"] = "lance"
    shuffle_mode: str = "global"
    resample: bool = True
    sample_fraction: float | None = None
    sample_seed: int | None = None
    weight: int = 1
    include_ids_file: str | None = None
    exclude_ids_file: str | None = None
    id_field: str = "id"

    def __post_init__(self) -> None:
        """Validate one child source declaration."""
        if not self.name:
            raise ValueError("KingllmRawSourceSpec.name must not be empty.")
        if not self.path:
            raise ValueError("KingllmRawSourceSpec.path must not be empty.")
        if not self.dataset_source:
            raise ValueError("KingllmRawSourceSpec.dataset_source must not be empty.")
        if not self.shuffle_mode:
            raise ValueError("KingllmRawSourceSpec.shuffle_mode must not be empty.")
        if not self.id_field:
            raise ValueError("KingllmRawSourceSpec.id_field must not be empty.")
        if self.weight <= 0:
            raise ValueError("KingllmRawSourceSpec.weight must be positive.")
        if self.sample_fraction is not None:
            if not 0 < self.sample_fraction <= 1:
                raise ValueError("KingllmRawSourceSpec.sample_fraction must be in (0, 1].")
            if self.sample_fraction < 1 and self.sample_seed is None:
                raise ValueError("KingllmRawSourceSpec.sample_seed is required when sample_fraction is below 1.")


@dataclass(frozen=True, slots=True)
class KingllmMixedRawSourceSpec:
    """Raw-row source mixture consumed before shared tokenization and packing."""

    sources: tuple[KingllmRawSourceSpec, ...]
    seed: int = 42
    mix_strategy: Literal["concat", "round_robin", "weighted_round_robin", "random", "weighted_random"] = (
        "weighted_random"
    )

    def __post_init__(self) -> None:
        """Validate child source names and mixture settings."""
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources:
            raise ValueError("KingllmMixedRawSourceSpec.sources must not be empty.")
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError("KingllmMixedRawSourceSpec source names must be unique.")
        if self.mix_strategy not in {
            "concat",
            "round_robin",
            "weighted_round_robin",
            "random",
            "weighted_random",
        }:
            raise ValueError("KingllmMixedRawSourceSpec.mix_strategy is unsupported.")
        if self.mix_strategy == "concat" and any(source.resample for source in self.sources[:-1]):
            raise ValueError("Concat mixtures require every non-final source to be finite.")


@dataclass(frozen=True, slots=True)
class KingllmLoaderSpec:
    """TorchLoader options with optional packed post-mix buffer shuffle."""

    batch_size: int
    num_workers: int = 0
    pin_memory: bool | None = None
    persistent_workers: bool = False
    multiprocessing_context: str = "spawn"
    drop_last: bool = True
    post_mix_shuffle: bool = False
    post_mix_shuffle_buffer_size: int = 10000
    post_mix_shuffle_initial: int | None = None
    post_mix_shuffle_seed: int | None = None

    def __post_init__(self) -> None:
        """Validate loader and post-mix shuffle options."""
        if self.batch_size <= 0:
            raise ValueError("KingllmLoaderSpec.batch_size must be positive.")
        if self.num_workers < 0:
            raise ValueError("KingllmLoaderSpec.num_workers must be non-negative.")
        if self.post_mix_shuffle and self.post_mix_shuffle_buffer_size <= 0:
            raise ValueError("KingllmLoaderSpec.post_mix_shuffle_buffer_size must be positive.")
        if self.post_mix_shuffle_initial is not None and self.post_mix_shuffle_initial <= 0:
            raise ValueError("KingllmLoaderSpec.post_mix_shuffle_initial must be positive when set.")


@dataclass(frozen=True, slots=True)
class KingllmDataSpec:
    """Complete recipe-local declaration for single or mixed KingLLM data."""

    source: KingllmRawSourceSpec | KingllmMixedRawSourceSpec
    sample: LLMSampleSpec
    packing: LLMPackingSpec
    loader: KingllmLoaderSpec
    distribution: LLMDistributionSpec | None = None

    @property
    def source_names(self) -> tuple[str, ...]:
        """Return deterministic source names in config order."""
        if isinstance(self.source, KingllmMixedRawSourceSpec):
            return tuple(source.name for source in self.source.sources)
        return (self.source.name,)
