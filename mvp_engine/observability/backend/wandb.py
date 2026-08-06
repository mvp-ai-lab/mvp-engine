import os
from collections.abc import Mapping
from pathlib import Path

import torch

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    from mvp_engine.observability import simple_info

    simple_info("Wandb is not installed!")
    _WANDB_AVAILABLE = False

from numbers import Number

from omegaconf import DictConfig, OmegaConf  # DictConfig kept for __init__ compat

from mvp_engine.distributed.utils import is_main_process

from .backend import Backend, LogMetricValue


class WandbBackend(Backend):
    """Log metrics, configs, and messages to Weights & Biases.

    Args:
        id: Unique identifier for the run (display name).
        project: Name of the wandb project.
        entity: Wandb username or team name.
        config: Dictionary or DictConfig to initialize the run with.
        path: Directory for wandb local files.
    """

    def __init__(
        self,
        id: str,
        project: str,
        entity: str | None = None,
        config: dict | DictConfig | None = None,
        path: Path | None = None,
    ) -> None:
        self.id = id
        self.enable = is_main_process() and _WANDB_AVAILABLE

        if self.enable:
            wandb_mode = os.getenv("WANDB_MODE")
            if wandb_mode is None and os.getenv("WANDB_API_KEY") is None:
                # Avoid interactive login and local service startup without credentials.
                wandb_mode = "disabled"

            # init wandb run
            wandb.init(
                project=project,
                entity=entity,
                name=id,
                config=OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else config,
                dir=str(path) if path else None,
                resume="allow",
                mode=wandb_mode,
            )

    def log_config(self, config: dict) -> None:
        """Update wandb config with provided config dict."""
        if self.enable:
            wandb.config.update(config, allow_val_change=True)

    def log_metrics(
        self,
        metrics: Mapping[str, LogMetricValue],
        step: int,
        epoch: int | None = None,
        total_steps: int | None = None,
    ) -> None:
        """Log metrics to wandb.

        Args:
            metrics: Mapping of metric names to values.
            step: Current training step (used as the x-axis).
            epoch: Optional epoch index (added as a metric).
            total_steps: Optional total number of training steps. Ignored by wandb backend.
        """
        if not self.enable or len(metrics) == 0:
            return

        log_dict = {}
        if epoch is not None:
            log_dict["epoch"] = epoch

        for k, v in metrics.items():
            if k == "eta":
                continue

            if isinstance(v, (Number, str)):
                log_dict[k] = v
            elif isinstance(v, torch.Tensor):
                log_dict[k] = v.item() if v.numel() == 1 else v.detach().cpu()
        if log_dict:
            wandb.log(log_dict, step=step)

    def destroy(self) -> None:
        """Finish the wandb run."""
        if self.enable:
            wandb.finish()
