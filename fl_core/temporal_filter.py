"""
Client-side Temporal Redundancy Filter with per-activity retention tracking
and activity-transition detection evaluation (Precision, Recall, F1, lag).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def compute_window_signature(X: np.ndarray) -> np.ndarray:
    """
    Compute a lightweight 27-dim time/energy descriptor per raw IMU window [N, C, T]:
    per-channel [mean, std, rms_energy]. Cost is O(C * T) (~0.05 ms on mobile CPU),
    far cheaper than a full neural network forward/backward pass.
    """
    mean = X.mean(axis=2)                                 # [N, C]
    std = X.std(axis=2)                                   # [N, C]
    rms = np.sqrt(np.mean(X * X, axis=2) + 1e-12)         # [N, C]
    sig = np.concatenate([mean, std, rms], axis=1)        # [N, 3*C]
    norms = np.linalg.norm(sig, axis=1, keepdims=True) + 1e-12
    return (sig / norms).astype(np.float32)


@dataclass
class TemporalFilterReport:
    threshold: float
    max_consecutive_skip: int
    total_windows: int
    retained_windows: int
    dropped_windows: int
    retention_rate: float
    compute_reduction_pct: float
    per_class_retention: Dict[str, float]
    transition_total: int
    transition_detected: int
    transition_recall: float
    transition_precision: float
    transition_f1: float
    mean_transition_lag_windows: float

    def to_dict(self) -> Dict:
        return asdict(self)


class TemporalSimilarityFilter:
    """
    Gating filter for streaming IMU windows.

    A window t is dropped (treated as redundant) if:
        cos_sim(sig(x_t), sig(x_last_retained)) > threshold
    AND consecutive_skips < max_consecutive_skip.

    Keeping max_consecutive_skip bounded prevents label starvation during
    prolonged sedentary episodes (e.g., sitting or laying) while still pruning
    redundant compute.
    """

    def __init__(self, threshold: float = 0.98, max_consecutive_skip: int = 10) -> None:
        self.threshold = float(threshold)
        self.max_consecutive_skip = int(max_consecutive_skip)

    def filter_sequence(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, TemporalFilterReport]:
        """
        Apply sequential temporal filtering to chronological windows X [N, C, T].

        Returns:
            keep_mask: boolean array [N] where True = window retained for compute
            report: detailed retention & transition-detection metrics
        """
        n = len(X)
        if n == 0:
            raise ValueError("Empty window sequence passed to TemporalSimilarityFilter.")

        sigs = compute_window_signature(X)
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[0] = True
        last_kept_sig = sigs[0]
        consec_skip = 0

        for i in range(1, n):
            sim = float(np.dot(sigs[i], last_kept_sig))
            if sim > self.threshold and consec_skip < self.max_consecutive_skip:
                keep_mask[i] = False
                consec_skip += 1
            else:
                keep_mask[i] = True
                last_kept_sig = sigs[i]
                consec_skip = 0

        retained = int(keep_mask.sum())
        dropped = n - retained
        retention_rate = retained / n

        per_class_retention: Dict[str, float] = {}
        trans_total = 0
        trans_detected = 0
        trans_recall = 1.0
        trans_precision = 1.0
        trans_f1 = 1.0
        mean_lag = 0.0

        if y is not None:
            unique_classes = sorted(int(c) for c in np.unique(y))
            for c in unique_classes:
                c_mask = y == c
                name = class_names[c] if class_names and c < len(class_names) else str(c)
                per_class_retention[name] = round(float(keep_mask[c_mask].mean()), 4)

            # Evaluate activity transitions: indices i >= 1 where y[i] != y[i - 1]
            transition_indices = np.where(y[1:] != y[:-1])[0] + 1
            trans_total = int(len(transition_indices))

            if trans_total > 0:
                lags: List[int] = []
                # A transition at t is detected immediately if keep_mask[t] is True,
                # or within a tolerance window of 1 step (1.28s with 50% overlap)
                immediate_hits = 0
                for idx in transition_indices:
                    if keep_mask[idx]:
                        immediate_hits += 1
                        lags.append(0)
                    else:
                        # Find next retained window before next transition
                        next_kept = np.where(keep_mask[idx:])[0]
                        lag = int(next_kept[0]) if len(next_kept) > 0 else (n - int(idx))
                        lags.append(lag)
                        if lag <= 1:
                            immediate_hits += 1

                trans_detected = immediate_hits
                trans_recall = trans_detected / trans_total
                # Trigger precision: fraction of kept windows at transition boundaries
                # or within 1 window of a true transition (also measure boundary F1)
                near_trans = np.zeros(n, dtype=bool)
                for idx in transition_indices:
                    near_trans[idx] = True
                    if idx + 1 < n:
                        near_trans[idx + 1] = True
                # True positives = kept windows that occur on a true transition
                # Note: kept windows also include periodic heartbeat frames (max_consecutive_skip)
                tp_strict = int(np.sum(keep_mask[transition_indices]))
                non_heartbeat_kept = max(1, retained)
                # Report strict transition recall (exact window) + lag
                trans_recall = tp_strict / trans_total
                # Precision of similarity-triggered wakes (excluding periodic heartbeats)
                # Recompute triggers excluding forced max_consecutive_skip heartbeats
                sim_triggered = np.zeros(n, dtype=bool)
                sim_triggered[0] = True
                prev_sig = sigs[0]
                c_skip = 0
                for i in range(1, n):
                    sim = float(np.dot(sigs[i], prev_sig))
                    if sim <= self.threshold:
                        sim_triggered[i] = True
                        prev_sig = sigs[i]
                        c_skip = 0
                    elif c_skip >= self.max_consecutive_skip:
                        prev_sig = sigs[i]
                        c_skip = 0
                    else:
                        c_skip += 1

                n_sim_trig = int(sim_triggered[1:].sum())
                tp_near = int(np.sum(sim_triggered & near_trans))
                trans_precision = tp_near / max(1, n_sim_trig)
                if trans_precision + trans_recall > 0:
                    trans_f1 = 2 * trans_precision * trans_recall / (trans_precision + trans_recall)
                else:
                    trans_f1 = 0.0
                mean_lag = float(np.mean(lags))

        report = TemporalFilterReport(
            threshold=self.threshold,
            max_consecutive_skip=self.max_consecutive_skip,
            total_windows=n,
            retained_windows=retained,
            dropped_windows=dropped,
            retention_rate=round(retention_rate, 4),
            compute_reduction_pct=round((1.0 - retention_rate) * 100.0, 2),
            per_class_retention=per_class_retention,
            transition_total=trans_total,
            transition_detected=trans_detected,
            transition_recall=round(trans_recall, 4),
            transition_precision=round(trans_precision, 4),
            transition_f1=round(trans_f1, 4),
            mean_transition_lag_windows=round(mean_lag, 4),
        )
        return keep_mask, report


def evaluate_inference_gating_accuracy(
    y_true: np.ndarray,
    y_pred_full: np.ndarray,
    keep_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Simulate streaming on-device inference with temporal gating:
    when keep_mask[t] is False, reuse the previous retained prediction without
    running a CNN forward pass. Compare full vs. gated accuracy.
    """
    y_pred_gated = np.empty_like(y_pred_full)
    last_pred = y_pred_full[0]
    for i in range(len(y_pred_full)):
        if keep_mask[i]:
            last_pred = y_pred_full[i]
        y_pred_gated[i] = last_pred

    full_acc = float(np.mean(y_pred_full == y_true))
    gated_acc = float(np.mean(y_pred_gated == y_true))
    return {
        "full_inference_accuracy": round(full_acc, 4),
        "gated_inference_accuracy": round(gated_acc, 4),
        "accuracy_delta": round(gated_acc - full_acc, 4),
        "forward_passes_saved_pct": round((1.0 - float(keep_mask.mean())) * 100.0, 2),
    }
