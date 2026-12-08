"""CIFAR-10 experiment package."""

from .models import build_model
from .train import TrainConfig, run_experiment

__all__ = ["build_model", "TrainConfig", "run_experiment"]