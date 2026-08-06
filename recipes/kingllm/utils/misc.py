"""Miscellaneous helpers for the kingllm recipe."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


@contextmanager
def evaluation_mode(module: nn.Module) -> Iterator[nn.Module]:
    """Run inference in evaluation mode and restore every layer on exit."""
    training_states = tuple((child, child.training) for child in module.modules())
    module.eval()
    try:
        with torch.inference_mode():
            yield module
    finally:
        for child, was_training in training_states:
            child.training = was_training
