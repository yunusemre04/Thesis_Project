"""
MotionSense raw 50 Hz smartphone IMU dataset loader & auto-downloader.

MotionSense (Malekzadeh et al., IoTDI 2019):
  - 24 subjects, 6 activities (dws, ups, wlk, jog, sit, std)
  - 50 Hz iPhone 6s DeviceMotion streams:
      userAcceleration.{x,y,z} (3), rotationRate.{x,y,z} (3), gravity.{x,y,z} (3)
  - Segmented into 128-sample (2.56s) sliding windows with 50% overlap (stride=64),
    producing exact [N, 9, 128] tensors identical in shape and sampling rate to UCI HAR!
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from fl_core.datasets.uci_har import HARDatasetSplit

MOTIONSENSE_URLS: List[str] = [
    "https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip",
    "https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip",
]

MOTIONSENSE_PREFIX_TO_IDX: Dict[str, int] = {
    "wlk": 0,  # WALKING
    "ups": 1,  # WALKING_UPSTAIRS
    "dws": 2,  # WALKING_DOWNSTAIRS
    "sit": 3,  # SITTING
    "std": 4,  # STANDING
    "jog": 5,  # JOGGING
}

MOTIONSENSE_LABELS: List[str] = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "JOGGING",
]

FEATURE_COLUMNS: List[str] = [
    "userAcceleration.x",
    "userAcceleration.y",
    "userAcceleration.z",
    "rotationRate.x",
    "rotationRate.y",
    "rotationRate.z",
    "gravity.x",
    "gravity.y",
    "gravity.z",
]


def download_motionsense(target_dir: Path) -> Path:
    """Download and extract MotionSense A_DeviceMotion_data if not already present."""
    data_dir = target_dir / "A_DeviceMotion_data"
    if data_dir.exists() and any(data_dir.iterdir()):
        return data_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "A_DeviceMotion_data.zip"

    if not zip_path.exists():
        last_err = None
        for url in MOTIONSENSE_URLS:
            try:
                print(f"[MotionSense] Downloading from {url} ...")
                urllib.request.urlretrieve(url, str(zip_path))
                break
            except Exception as exc:
                last_err = exc
        if not zip_path.exists():
            raise RuntimeError(
                f"Failed to download MotionSense automatically: {last_err}. "
                f"Download A_DeviceMotion_data.zip manually into {target_dir}."
            )

    print(f"[MotionSense] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    # Locate extracted A_DeviceMotion_data directory (handles nested __MACOSX or root)
    if data_dir.exists():
        return data_dir
    for candidate in target_dir.rglob("A_DeviceMotion_data"):
        if candidate.is_dir() and "__MACOSX" not in str(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find A_DeviceMotion_data after extracting {zip_path}")


def _segment_stream(values: np.ndarray, window_size: int = 128, stride: int = 64) -> np.ndarray:
    """Segment [T, 9] stream into [M, 9, window_size] contiguous chronological windows."""
    n_samples = values.shape[0]
    if n_samples < window_size:
        return np.empty((0, values.shape[1], window_size), dtype=np.float32)

    starts = range(0, n_samples - window_size + 1, stride)
    windows = [values[s : s + window_size].T for s in starts]
    return np.asarray(windows, dtype=np.float32)


def load_motionsense_raw(
    dataset_path: Optional[str] = None,
    window_size: int = 128,
    stride: int = 64,
    auto_download: bool = True,
    seed: int = 42,
) -> HARDatasetSplit:
    """
    Load MotionSense 50 Hz raw IMU windows with subject-disjoint splits:
      - 15 Train subjects / 3 Validation subjects / 6 Test subjects (24 total).
      - Train-only per-channel z-score normalization (zero leakage).
    """
    if dataset_path:
        base_dir = Path(dataset_path)
    elif os.environ.get("MOTIONSENSE_PATH"):
        base_dir = Path(os.environ["MOTIONSENSE_PATH"])
    else:
        base_dir = Path(__file__).resolve().parents[2] / "data" / "motionsense"

    if (base_dir / "A_DeviceMotion_data").exists():
        data_dir = base_dir / "A_DeviceMotion_data"
    elif base_dir.name == "A_DeviceMotion_data" and base_dir.exists():
        data_dir = base_dir
    elif auto_download:
        data_dir = download_motionsense(base_dir)
    else:
        raise FileNotFoundError(f"MotionSense dataset not found in {base_dir}")

    X_list, y_list, subj_list = [], [], []

    # Sort deterministically so temporal order per subject is preserved
    trial_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    for trial_dir in trial_dirs:
        prefix = trial_dir.name.split("_")[0]
        if prefix not in MOTIONSENSE_PREFIX_TO_IDX:
            continue
        label_idx = MOTIONSENSE_PREFIX_TO_IDX[prefix]

        csv_files = sorted(trial_dir.glob("sub_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
        for csv_path in csv_files:
            subj_id = int(csv_path.stem.split("_")[1])
            df = pd.read_csv(csv_path)
            vals = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            wins = _segment_stream(vals, window_size=window_size, stride=stride)
            if len(wins) == 0:
                continue
            X_list.append(wins)
            y_list.append(np.full(len(wins), label_idx, dtype=np.int64))
            subj_list.append(np.full(len(wins), subj_id, dtype=np.int64))

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    subj_all = np.concatenate(subj_list, axis=0)

    # Strictly subject-disjoint split: 15 train / 3 val / 6 test
    unique_subjects = sorted(int(s) for s in np.unique(subj_all))
    rng = np.random.RandomState(seed)
    perm = list(rng.permutation(unique_subjects))
    test_subjects = sorted(perm[:6])
    val_subjects = sorted(perm[6:9])
    train_subjects = sorted(perm[9:])

    tr_mask = np.isin(subj_all, train_subjects)
    va_mask = np.isin(subj_all, val_subjects)
    te_mask = np.isin(subj_all, test_subjects)

    X_train, y_train, s_train = X_all[tr_mask], y_all[tr_mask], subj_all[tr_mask]
    X_val, y_val, s_val = X_all[va_mask], y_all[va_mask], subj_all[va_mask]
    X_test, y_test, s_test = X_all[te_mask], y_all[te_mask], subj_all[te_mask]

    assert set(np.unique(s_train)).isdisjoint(set(np.unique(s_val)))
    assert set(np.unique(s_train)).isdisjoint(set(np.unique(s_test)))
    assert set(np.unique(s_val)).isdisjoint(set(np.unique(s_test)))

    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-8).astype(np.float32)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return HARDatasetSplit(
        dataset_name="motionsense_raw",
        X_train=X_train,
        y_train=y_train,
        subjects_train=s_train,
        X_val=X_val,
        y_val=y_val,
        subjects_val=s_val,
        X_test=X_test,
        y_test=y_test,
        subjects_test=s_test,
        class_names=list(MOTIONSENSE_LABELS),
        channel_mean=mean,
        channel_std=std,
    )
