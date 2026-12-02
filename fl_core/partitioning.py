"""
Federated client partitioning strategies and quantitative non-IID heterogeneity metrics.

Supports:
  1. Natural subject-level partitioning (each training subject is one edge client)
  2. Dirichlet label-skew partitioning Dir(beta) across K clients (e.g., beta=0.5, 0.1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class ClientDataset:
    client_id: str
    X: np.ndarray  # [n_k, 9, 128]
    y: np.ndarray  # [n_k]

    @property
    def num_samples(self) -> int:
        return int(len(self.y))


def partition_natural_subjects(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
) -> Dict[str, ClientDataset]:
    """Treat each unique training subject as one independent FL client."""
    clients: Dict[str, ClientDataset] = {}
    for subj in sorted(int(s) for s in np.unique(subjects_train)):
        idx = np.where(subjects_train == subj)[0]
        cid = f"subject_{subj:02d}"
        clients[cid] = ClientDataset(client_id=cid, X=X_train[idx], y=y_train[idx])
    return clients


def partition_dirichlet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_clients: int = 18,
    beta: float = 0.5,
    min_samples_per_client: int = 20,
    seed: int = 42,
) -> Dict[str, ClientDataset]:
    """
    Partition training data across `num_clients` using Dirichlet(beta) class-proportion
    sampling to simulate severe non-IID label skew and quantity imbalance.
    """
    rng = np.random.RandomState(seed)
    num_classes = int(np.max(y_train)) + 1

    for _attempt in range(100):
        client_indices: List[List[int]] = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(y_train == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.full(num_clients, beta))
            # Balance slightly if any client already got excessive samples
            counts = np.floor(proportions * len(idx_c)).astype(int)
            remainder = len(idx_c) - int(counts.sum())
            if remainder > 0:
                extra = rng.choice(num_clients, size=remainder, replace=True, p=proportions)
                for e in extra:
                    counts[e] += 1

            cursor = 0
            for k in range(num_clients):
                cnt = counts[k]
                if cnt > 0:
                    client_indices[k].extend(idx_c[cursor : cursor + cnt].tolist())
                    cursor += cnt

        if min(len(idxs) for idxs in client_indices) >= min_samples_per_client:
            clients: Dict[str, ClientDataset] = {}
            for k, idxs in enumerate(client_indices):
                idxs_sorted = np.sort(np.asarray(idxs, dtype=np.int64))
                cid = f"client_{k:02d}"
                clients[cid] = ClientDataset(
                    client_id=cid,
                    X=X_train[idxs_sorted],
                    y=y_train[idxs_sorted],
                )
            return clients

    raise RuntimeError(
        f"Could not satisfy min_samples_per_client={min_samples_per_client} "
        f"for Dirichlet(beta={beta}, num_clients={num_clients})."
    )


def compute_heterogeneity_stats(
    clients: Dict[str, ClientDataset],
    num_classes: int,
) -> Dict:
    """
    Compute quantitative non-IID metrics across clients:
      - Mean Total Variation (TV) distance between client label distributions and global distribution
      - Mean Jensen-Shannon divergence (nats)
      - Client sample-size min/mean/std/max
      - Mean number of active classes per client
    """
    all_y = np.concatenate([c.y for c in clients.values()])
    global_dist = np.bincount(all_y, minlength=num_classes).astype(np.float64)
    global_dist /= global_dist.sum()

    tv_list, js_list, active_classes, counts = [], [], [], []
    eps = 1e-12
    for c in clients.values():
        counts.append(c.num_samples)
        p = np.bincount(c.y, minlength=num_classes).astype(np.float64)
        p /= p.sum()
        active_classes.append(int(np.sum(p > 0)))
        tv = 0.5 * float(np.sum(np.abs(p - global_dist)))
        m = 0.5 * (p + global_dist)
        kl_pm = float(np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0)))
        kl_qm = float(np.sum(np.where(global_dist > 0, global_dist * np.log((global_dist + eps) / (m + eps)), 0.0)))
        tv_list.append(tv)
        js_list.append(0.5 * (kl_pm + kl_qm))

    return {
        "num_clients": len(clients),
        "samples_min": int(np.min(counts)),
        "samples_mean": round(float(np.mean(counts)), 2),
        "samples_std": round(float(np.std(counts)), 2),
        "samples_max": int(np.max(counts)),
        "mean_active_classes": round(float(np.mean(active_classes)), 2),
        "mean_tv_distance": round(float(np.mean(tv_list)), 4),
        "mean_js_divergence": round(float(np.mean(js_list)), 4),
    }
