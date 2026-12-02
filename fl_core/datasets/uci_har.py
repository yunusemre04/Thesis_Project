"""
Raw 9-channel Inertial Signals loader for the UCI HAR dataset.

Preserves:
  - Official 9 held-out test subjects (strictly untouched until final testing)
  - Strictly subject-disjoint Train (18 subjects) / Validation (3 subjects) split
  - Train-only per-channel z-score standardization (zero validation/test leakage)
  - Chronological window ordering per subject (required for temporal similarity filtering)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

UCI_HAR_LABELS: List[str] = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

INERTIAL_CHANNELS: List[str] = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


@dataclass
class HARDatasetSplit:
    """Container for strictly subject-disjoint HAR dataset splits."""

    dataset_name: str
    X_train: np.ndarray          # [N_train, 9, 128] float32
    y_train: np.ndarray          # [N_train] int64
    subjects_train: np.ndarray   # [N_train] int64
    X_val: np.ndarray            # [N_val, 9, 128] float32
    y_val: np.ndarray            # [N_val] int64
    subjects_val: np.ndarray     # [N_val] int64
    X_test: np.ndarray           # [N_test, 9, 128] float32
    y_test: np.ndarray           # [N_test] int64
    subjects_test: np.ndarray    # [N_test] int64
    class_names: List[str]
    channel_mean: np.ndarray     # [1, 9, 1] float32 (fitted strictly on X_train)
    channel_std: np.ndarray      # [1, 9, 1] float32 (fitted strictly on X_train)

    def metadata(self) -> Dict:
        return {
            "dataset_name": self.dataset_name,
            "num_channels": int(self.X_train.shape[1]),
            "window_size": int(self.X_train.shape[2]),
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "train_samples": int(len(self.y_train)),
            "val_samples": int(len(self.y_val)),
            "test_samples": int(len(self.y_test)),
            "train_subjects": [int(s) for s in sorted(np.unique(self.subjects_train))],
            "val_subjects": [int(s) for s in sorted(np.unique(self.subjects_val))],
            "test_subjects": [int(s) for s in sorted(np.unique(self.subjects_test))],
        }


def _load_split_signals(root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_dir = root / split / "Inertial Signals"
    if not sig_dir.exists():
        raise FileNotFoundError(f"UCI HAR Inertial Signals directory not found: {sig_dir}")

    channels = []
    for ch in INERTIAL_CHANNELS:
        fpath = sig_dir / f"{ch}_{split}.txt"
        arr = np.loadtxt(fpath, dtype=np.float32)  # [N, 128]
        channels.append(arr)

    X = np.stack(channels, axis=1)  # [N, 9, 128]
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subjects


def resolve_uci_har_path(dataset_path: Optional[str] = None) -> Path:
    """Resolve UCI HAR dataset path across local workspace and Colab environments."""
    candidates = []
    if dataset_path:
        candidates.append(Path(dataset_path))
    env_path = os.environ.get("UCI_HAR_PATH")
    if env_path:
        candidates.append(Path(env_path))

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    parent_root = here.parents[3]
    candidates.extend([
        repo_root / "data" / "UCI_HAR_Dataset",
        parent_root / "Thesis_Project" / "API" / "UCI_HAR_Dataset",
        parent_root / "Thesis_Project" / "Model Training" / "UCI_HAR_Dataset",
        Path("/content/UCI_HAR_Dataset"),
        Path("/content/drive/MyDrive/UCI_HAR_Dataset"),
    ])

    for p in candidates:
        if (p / "train" / "Inertial Signals").exists():
            return p

    raise FileNotFoundError(
        "Could not locate UCI_HAR_Dataset with raw Inertial Signals. "
        "Pass --data-dir or set UCI_HAR_PATH."
    )


def load_uci_har_raw(
    dataset_path: Optional[str] = None,
    val_subjects: Optional[List[int]] = None,
    seed: int = 42,
) -> HARDatasetSplit:
    """
    Load raw 9-channel UCI HAR windows with zero-leakage subject-disjoint splits.

    Official test split (9 subjects: 2,4,9,10,12,13,18,20,24) is preserved untouched.
    Official train split (21 subjects) is split into 18 train subjects and 3 val subjects.
    """
    root = resolve_uci_har_path(dataset_path)
    X_tr_all, y_tr_all, subj_tr_all = _load_split_signals(root, "train")
    X_test, y_test, subj_test = _load_split_signals(root, "test")

    unique_train_subjects = sorted(int(s) for s in np.unique(subj_tr_all))
    if val_subjects is None:
        rng = np.random.RandomState(seed)
        val_subjects = sorted(int(s) for s in rng.choice(unique_train_subjects, size=3, replace=False))
    val_set = set(val_subjects)

    val_mask = np.isin(subj_tr_all, list(val_set))
    train_mask = ~val_mask

    X_train, y_train, subj_train = X_tr_all[train_mask], y_tr_all[train_mask], subj_tr_all[train_mask]
    X_val, y_val, subj_val = X_tr_all[val_mask], y_tr_all[val_mask], subj_tr_all[val_mask]

    # Verify strict subject disjointness
    assert set(np.unique(subj_train)).isdisjoint(set(np.unique(subj_val))), "Train/Val subject leakage!"
    assert set(np.unique(subj_train)).isdisjoint(set(np.unique(subj_test))), "Train/Test subject leakage!"
    assert set(np.unique(subj_val)).isdisjoint(set(np.unique(subj_test))), "Val/Test subject leakage!"

    # Fit per-channel normalization strictly on training split
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-8).astype(np.float32)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return HARDatasetSplit(
        dataset_name="uci_har_raw",
        X_train=X_train,
        y_train=y_train,
        subjects_train=subj_train,
        X_val=X_val,
        y_val=y_val,
        subjects_val=subj_val,
        X_test=X_test,
        y_test=y_test,
        subjects_test=subj_test,
        class_names=list(UCI_HAR_LABELS),
        channel_mean=mean,
        channel_std=std,
    )
