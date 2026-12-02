"""Unified Centralized, Local-Only, and Federated Learning trainers."""

from fl_core.algorithms.trainers import (
    FLConfig,
    evaluate_model,
    train_centralized,
    train_local_only,
    train_federated,
)

__all__ = [
    "FLConfig",
    "evaluate_model",
    "train_centralized",
    "train_local_only",
    "train_federated",
]
