"""
Unified PyTorch Training Engine for Centralized DL, Local-Only, FedAvg, FedProx,
FedPer, and Proposed SecAda-FedHAR under strictly matched budgets and zero test leakage.

Key methodological guarantees:
  - Early stopping & best-checkpoint selection strictly monitor Validation Loss (X_val, y_val).
  - Test Set (X_test, y_test) is evaluated ONLY ONCE after training finishes.
  - Sample-weighted delta aggregation matches Eq. (3) and Algorithm 1 exactly:
        w_{t+1} = w_t + sum_{k in U_t} (n_k / sum_{j in U_t} n_j) * Delta w_k
  - Exact per-round byte accounting (uplink + downlink + SecAgg protocol metadata)
    and wall-clock timing breakdown (local compute, compression, SecAgg crypto, aggregation).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from fl_core.compression import (
    AdaptiveUpdateCompressor,
    flatten_state_dict,
    generate_shared_subspace_indices,
    unflatten_to_state_dict,
)
from fl_core.datasets.uci_har import HARDatasetSplit
from fl_core.models import HARNet1D, summarize_model
from fl_core.partitioning import ClientDataset
from fl_core.secagg import run_secagg_round
from fl_core.temporal_filter import TemporalSimilarityFilter, evaluate_inference_gating_accuracy


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """Evaluate accuracy, loss, macro-F1, weighted-F1, per-class accuracy, and confusion matrix."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    preds_all = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(yb)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())

    y_pred = np.concatenate(preds_all, axis=0)
    avg_loss = total_loss / max(1, len(y))
    acc = float(accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y, y_pred, average="weighted", zero_division=0))
    num_classes = len(class_names) if class_names else int(max(y.max(), y_pred.max()) + 1)
    cm = confusion_matrix(y, y_pred, labels=list(range(num_classes)))

    per_class = {}
    for idx in range(num_classes):
        denom = int(cm[idx].sum())
        c_acc = float(cm[idx, idx] / denom) if denom > 0 else 0.0
        cname = class_names[idx] if class_names and idx < len(class_names) else str(idx)
        per_class[cname] = round(c_acc, 4)

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred,
    }


def _strip_predictions(metrics: Dict) -> Dict:
    return {k: v for k, v in metrics.items() if k != "y_pred"}


@dataclass
class FLConfig:
    method: str = "secada_fedhar"          # fedavg | fedprox | fedper | secada_fedhar
    num_rounds: int = 60
    clients_per_round: int = 8
    local_epochs: int = 3
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    prox_mu: float = 0.0                   # > 0 for FedProx / SecAda non-IID stability
    use_temporal_filter: bool = False
    temporal_threshold: float = 0.98
    temporal_max_skip: int = 10
    compression_mode: str = "none"         # none | shared_subspace | ef_topk
    keep_ratio: float = 1.0                # 1.0, 0.5, 0.25, 0.10
    quant_bits: int = 32                   # 32 | 16 | 8
    use_error_feedback: bool = True
    use_secagg: bool = False
    dropout_rate: float = 0.0
    threshold_ratio: float = 0.6
    seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)


def train_centralized(
    split: HARDatasetSplit,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    seed: int = 42,
) -> Tuple[HARNet1D, Dict]:
    """Centralized DL baseline trained on pooled X_train with validation-only early stopping."""
    set_seed(seed)
    device = get_device()
    model = HARNet1D(
        in_channels=split.X_train.shape[1],
        num_classes=len(split.class_names),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(split.X_train), torch.from_numpy(split.y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_ctr = 0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": []}

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)

        train_loss = running_loss / len(split.y_train)
        val_metrics = evaluate_model(model, split.X_val, split.y_val, device, class_names=split.class_names)
        scheduler.step(val_metrics["loss"])

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, split.X_test, split.y_test, device, class_names=split.class_names)
    summary = summarize_model(copy.deepcopy(model).cpu())

    result = {
        "method": "centralized_dl",
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "train_time_sec": round(train_time_s, 3),
        "val_best_loss": round(best_val_loss, 4),
        "test_metrics": _strip_predictions(test_metrics),
        "model_summary": summary.to_dict(),
        "history": history,
    }
    return model, result


def train_local_only(
    split: HARDatasetSplit,
    clients: Dict[str, ClientDataset],
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict:
    """
    Independent Local-Only baseline (zero federation):
    Each client trains a separate HARNet1D solely on its own private data and is evaluated
    on the held-out global test set to quantify the exact benefit of federated collaboration.
    """
    set_seed(seed)
    device = get_device()
    criterion = nn.CrossEntropyLoss()

    client_accs = []
    client_f1s = []
    t0 = time.perf_counter()

    for cid, cdata in sorted(clients.items()):
        model = HARNet1D(
            in_channels=split.X_train.shape[1],
            num_classes=len(split.class_names),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(cdata.X), torch.from_numpy(cdata.y)),
            batch_size=min(batch_size, max(4, cdata.num_samples)),
            shuffle=True,
        )
        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                opt.step()

        tm = evaluate_model(model, split.X_test, split.y_test, device, class_names=split.class_names)
        client_accs.append(tm["accuracy"])
        client_f1s.append(tm["macro_f1"])

    total_time_s = time.perf_counter() - t0
    return {
        "method": "local_only",
        "seed": seed,
        "num_clients": len(clients),
        "train_time_sec": round(total_time_s, 3),
        "test_metrics": {
            "accuracy": round(float(np.mean(client_accs)), 4),
            "accuracy_std_across_clients": round(float(np.std(client_accs)), 4),
            "macro_f1": round(float(np.mean(client_f1s)), 4),
            "macro_f1_std_across_clients": round(float(np.std(client_f1s)), 4),
            "min_client_accuracy": round(float(np.min(client_accs)), 4),
            "max_client_accuracy": round(float(np.max(client_accs)), 4),
        },
    }


def _train_one_client(
    global_model: HARNet1D,
    X_local: np.ndarray,
    y_local: np.ndarray,
    cfg: FLConfig,
    device: torch.device,
    personalized_head_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Train one client locally for cfg.local_epochs (with optional FedProx proximal term)."""
    local_model = copy.deepcopy(global_model).to(device)
    if personalized_head_state is not None:
        sd = local_model.state_dict()
        for k, v in personalized_head_state.items():
            sd[k] = v.to(device)
        local_model.load_state_dict(sd)

    global_params = [p.detach().clone() for p in global_model.parameters()]
    opt = torch.optim.AdamW(local_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_local), torch.from_numpy(y_local)),
        batch_size=min(cfg.batch_size, max(4, len(y_local))),
        shuffle=True,
    )

    local_model.train()
    last_loss = 0.0
    for _ in range(cfg.local_epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(local_model(xb), yb)
            if cfg.prox_mu > 0.0:
                prox = 0.0
                for p_loc, p_glob in zip(local_model.parameters(), global_params):
                    prox = prox + torch.sum((p_loc - p_glob) ** 2)
                loss = loss + 0.5 * cfg.prox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=5.0)
            opt.step()
            epoch_loss += float(loss.item()) * len(yb)
        last_loss = epoch_loss / max(1, len(y_local))

    return {k: v.detach().cpu() for k, v in local_model.state_dict().items()}, last_loss


def train_federated(
    split: HARDatasetSplit,
    clients: Dict[str, ClientDataset],
    cfg: FLConfig,
) -> Tuple[HARNet1D, Dict]:
    """
    Unified Federated Learning training loop supporting:
      - FedAvg (standard sample-weighted delta aggregation)
      - FedProx (proximal regularization mu > 0)
      - FedPer (federated Conv1D body + personalized local classifier head)
      - SecAda-FedHAR (Temporal filter + Shared-subspace compression + Dropout-resilient SecAgg)

    Explicitly prevents incompatible combinations:
      If cfg.use_secagg and cfg.compression_mode == "ef_topk", raises ValueError because
      uncoordinated client-specific sparse index sets cannot cancel additive pairwise masks!
    """
    if cfg.use_secagg and cfg.compression_mode == "ef_topk":
        raise ValueError(
            "Technical incompatibility: Unstructured client-specific EF-Top-k cannot be combined "
            "with additive pairwise SecAgg masks because clients sparsify disjoint index sets. "
            "Use compression_mode='shared_subspace' (or 'none') with use_secagg=True."
        )

    set_seed(cfg.seed)
    rng = np.random.RandomState(cfg.seed)
    device = get_device()

    global_model = HARNet1D(
        in_channels=split.X_train.shape[1],
        num_classes=len(split.class_names),
    ).to(device)

    global_flat_init, flat_meta = flatten_state_dict(global_model.state_dict())
    total_params = int(global_flat_init.size)
    uncompressed_bytes = total_params * 4

    # ------------------------------------------------------------------
    # Optional client-side Temporal Similarity Filter (applied to local streams)
    # ------------------------------------------------------------------
    filtered_clients: Dict[str, ClientDataset] = {}
    temporal_reports: List[Dict] = []
    if cfg.use_temporal_filter:
        tfilter = TemporalSimilarityFilter(
            threshold=cfg.temporal_threshold,
            max_consecutive_skip=cfg.temporal_max_skip,
        )
        for cid, cdata in sorted(clients.items()):
            keep_mask, rep = tfilter.filter_sequence(
                cdata.X, cdata.y, class_names=split.class_names
            )
            filtered_clients[cid] = ClientDataset(
                client_id=cid, X=cdata.X[keep_mask], y=cdata.y[keep_mask]
            )
            temporal_reports.append(rep.to_dict())
    else:
        filtered_clients = clients

    compressor = AdaptiveUpdateCompressor(
        total_params=total_params,
        mode=cfg.compression_mode,
        keep_ratio=cfg.keep_ratio,
        bits=cfg.quant_bits,
        use_error_feedback=cfg.use_error_feedback,
        use_zlib=True,
    )

    # Personalized heads storage for FedPer
    is_fedper = cfg.method == "fedper"
    head_keys = set(global_model.head_state_keys())
    personal_heads: Dict[str, Dict[str, torch.Tensor]] = {}

    client_ids = sorted(filtered_clients.keys())
    best_val_loss = float("inf")
    best_state = copy.deepcopy(global_model.state_dict())
    best_round = 0
    patience_ctr = 0

    history = {
        "round": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "uplink_bytes_per_client": [],
        "downlink_bytes_per_client": [],
    }

    # Detailed timing & communication accumulators
    time_local_compute_s = 0.0
    time_compression_s = 0.0
    time_secagg_client_s = 0.0
    time_secagg_server_s = 0.0
    time_aggregation_s = 0.0
    total_uplink_bytes = 0
    total_downlink_bytes = 0
    secagg_errors: List[float] = []
    secagg_l2_errors: List[float] = []
    secagg_overhead_bytes_list: List[int] = []
    compression_ratios: List[float] = []

    t_wall_start = time.perf_counter()

    for rnd in range(1, cfg.num_rounds + 1):
        k_select = min(cfg.clients_per_round, len(client_ids))
        selected = sorted(str(c) for c in rng.choice(client_ids, size=k_select, replace=False))

        global_state_cpu = {k: v.detach().cpu() for k, v in global_model.state_dict().items()}
        global_flat, _ = flatten_state_dict(global_state_cpu)

        # Shared subspace indices (server broadcasts 4-byte round seed -> negligible downlink)
        shared_idx = None
        if cfg.compression_mode == "shared_subspace":
            shared_idx = generate_shared_subspace_indices(
                total_params=total_params,
                keep_ratio=cfg.keep_ratio,
                round_idx=rnd,
                seed=cfg.seed,
            )

        # Downlink cost per client: full global model weights (FP32) + 4B subspace seed
        downlink_per_client = uncompressed_bytes + (4 if shared_idx is not None else 0)
        total_downlink_bytes += downlink_per_client * len(selected)

        # ------------------------------------------------------------------
        # Local Client Training
        # ------------------------------------------------------------------
        t_comp0 = time.perf_counter()
        raw_deltas: Dict[str, np.ndarray] = {}
        client_samples: Dict[str, int] = {}
        round_losses: List[float] = []

        for cid in selected:
            cdata = filtered_clients[cid]
            p_head = personal_heads.get(cid) if is_fedper else None
            local_state, c_loss = _train_one_client(
                global_model, cdata.X, cdata.y, cfg, device, personalized_head_state=p_head
            )
            round_losses.append(c_loss)
            client_samples[cid] = cdata.num_samples

            if is_fedper:
                personal_heads[cid] = {k: local_state[k].clone() for k in head_keys}
                # Zero out head deltas so only shared Conv1D body is aggregated globally
                for k in head_keys:
                    local_state[k] = global_state_cpu[k].clone()

            local_flat, _ = flatten_state_dict(local_state)
            raw_deltas[cid] = local_flat - global_flat

        time_local_compute_s += time.perf_counter() - t_comp0

        # ------------------------------------------------------------------
        # Compression & Wire Serialization Accounting
        # ------------------------------------------------------------------
        t_c0 = time.perf_counter()
        client_reconstructed_deltas: Dict[str, np.ndarray] = {}
        round_uplink_bytes_list: List[int] = []

        for cid in selected:
            wire, recon_delta, c_metrics = compressor.compress(
                client_id=cid, delta=raw_deltas[cid], shared_indices=shared_idx
            )
            client_reconstructed_deltas[cid] = recon_delta
            round_uplink_bytes_list.append(c_metrics.compressed_bytes)
            compression_ratios.append(c_metrics.reduction_pct)

        time_compression_s += time.perf_counter() - t_c0

        # ------------------------------------------------------------------
        # Aggregation (Plaintext Sample-Weighted vs. Dropout-Resilient SecAgg)
        # ------------------------------------------------------------------
        t_agg0 = time.perf_counter()
        if cfg.use_secagg:
            # In SecAgg, clients multiply their subspace delta by sample count n_k before masking
            # (or submit sample counts in metadata so server divides by sum_{u in U_t} n_u).
            active_idx = shared_idx if shared_idx is not None else np.arange(total_params, dtype=np.uint32)
            weighted_sub_updates = {
                cid: client_reconstructed_deltas[cid][active_idx] * float(client_samples[cid])
                for cid in selected
            }
            agg_sub_sum, surviving_ids, sa_stats = run_secagg_round(
                client_updates=weighted_sub_updates,
                round_id=rnd,
                dropout_rate=cfg.dropout_rate,
                threshold_ratio=cfg.threshold_ratio,
                rng=rng,
                verify_exactness=True,
            )
            total_surv_samples = sum(client_samples[cid] for cid in surviving_ids)
            avg_sub_delta = agg_sub_sum / max(1.0, float(total_surv_samples))

            agg_delta = np.zeros(total_params, dtype=np.float32)
            agg_delta[active_idx] = avg_sub_delta

            time_secagg_client_s += (sa_stats.client_crypto_time_ms / 1000.0) * sa_stats.surviving_clients
            time_secagg_server_s += sa_stats.server_unmask_time_ms / 1000.0
            secagg_errors.append(sa_stats.max_abs_reconstruction_error)
            secagg_l2_errors.append(sa_stats.l2_reconstruction_error)
            secagg_overhead_bytes_list.append(sa_stats.protocol_overhead_bytes_per_client)

            # Actual uplink bytes in SecAgg = masked uint32 ring vector + crypto protocol overhead
            eff_uplink_per_client = sa_stats.masked_payload_bytes_per_client + sa_stats.protocol_overhead_bytes_per_client
            total_uplink_bytes += eff_uplink_per_client * sa_stats.surviving_clients
            avg_uplink_round = eff_uplink_per_client
        else:
            # Simulate client dropouts identically even without SecAgg for fair comparison
            n_drops = int(np.floor(cfg.dropout_rate * len(selected)))
            if n_drops > 0 and len(selected) - n_drops >= 1:
                drop_set = set(str(c) for c in rng.choice(selected, size=n_drops, replace=False))
                surviving_ids = [cid for cid in selected if cid not in drop_set]
            else:
                surviving_ids = selected

            total_surv_samples = sum(client_samples[cid] for cid in surviving_ids)
            agg_delta = np.zeros(total_params, dtype=np.float32)
            for cid in surviving_ids:
                w_k = client_samples[cid] / max(1.0, float(total_surv_samples))
                agg_delta += w_k * client_reconstructed_deltas[cid]

            avg_uplink_round = int(np.mean(round_uplink_bytes_list))
            total_uplink_bytes += int(sum(round_uplink_bytes_list[: len(surviving_ids)]))

        # Apply exact aggregated weight delta: w_{t+1} = w_t + agg_delta
        new_global_flat = global_flat + agg_delta
        new_state = unflatten_to_state_dict(new_global_flat, flat_meta, global_state_cpu)
        global_model.load_state_dict({k: v.to(device) for k, v in new_state.items()})
        time_aggregation_s += time.perf_counter() - t_agg0

        # ------------------------------------------------------------------
        # Validation-only evaluation (ZERO test leakage!)
        # ------------------------------------------------------------------
        val_metrics = evaluate_model(
            global_model, split.X_val, split.y_val, device, class_names=split.class_names
        )
        history["round"].append(rnd)
        history["train_loss"].append(round(float(np.mean(round_losses)), 4))
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["uplink_bytes_per_client"].append(avg_uplink_round)
        history["downlink_bytes_per_client"].append(downlink_per_client)

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(global_model.state_dict())
            best_round = rnd
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= cfg.patience:
                break

    wall_time_s = time.perf_counter() - t_wall_start
    global_model.load_state_dict(best_state)

    # Final untouched test evaluation
    test_metrics = evaluate_model(
        global_model, split.X_test, split.y_test, device, class_names=split.class_names
    )

    # Evaluate inference-time temporal gating on test stream if temporal filter enabled
    inference_gating_stats = None
    if cfg.use_temporal_filter:
        tfilter_test = TemporalSimilarityFilter(
            threshold=cfg.temporal_threshold,
            max_consecutive_skip=cfg.temporal_max_skip,
        )
        keep_mask_test, test_filter_rep = tfilter_test.filter_sequence(
            split.X_test, split.y_test, class_names=split.class_names
        )
        gating_eval = evaluate_inference_gating_accuracy(
            split.y_test, test_metrics["y_pred"], keep_mask_test
        )
        inference_gating_stats = {
            "test_stream_filter_report": test_filter_rep.to_dict(),
            "gated_inference_eval": gating_eval,
        }

    # Aggregate client-side temporal filter summary
    train_temporal_summary = None
    if temporal_reports:
        train_temporal_summary = {
            "mean_retention_rate": round(float(np.mean([r["retention_rate"] for r in temporal_reports])), 4),
            "mean_compute_reduction_pct": round(float(np.mean([r["compute_reduction_pct"] for r in temporal_reports])), 2),
            "mean_transition_recall": round(float(np.mean([r["transition_recall"] for r in temporal_reports])), 4),
            "mean_transition_f1": round(float(np.mean([r["transition_f1"] for r in temporal_reports])), 4),
            "mean_transition_lag_windows": round(float(np.mean([r["mean_transition_lag_windows"] for r in temporal_reports])), 4),
        }

    mean_uplink_round = float(np.mean(history["uplink_bytes_per_client"]))
    uplink_reduction_pct = round((1.0 - mean_uplink_round / uncompressed_bytes) * 100.0, 2)

    result = {
        "method": cfg.method,
        "config": cfg.to_dict(),
        "best_round": best_round,
        "rounds_run": len(history["round"]),
        "val_best_loss": round(best_val_loss, 4),
        "test_metrics": _strip_predictions(test_metrics),
        "model_summary": summarize_model(copy.deepcopy(global_model).cpu()).to_dict(),
        "communication": {
            "uncompressed_model_bytes": uncompressed_bytes,
            "mean_uplink_bytes_per_client_round": round(mean_uplink_round, 1),
            "mean_downlink_bytes_per_client_round": downlink_per_client,
            "uplink_reduction_vs_fp32_pct": uplink_reduction_pct,
            "total_uplink_mb": round(total_uplink_bytes / (1024.0 * 1024.0), 3),
            "total_downlink_mb": round(total_downlink_bytes / (1024.0 * 1024.0), 3),
            "mean_codec_reduction_pct": round(float(np.mean(compression_ratios)), 2) if compression_ratios else 0.0,
        },
        "timing_breakdown_sec": {
            "total_wall_sec": round(wall_time_s, 3),
            "local_compute_sec": round(time_local_compute_s, 3),
            "compression_codec_sec": round(time_compression_s, 3),
            "secagg_client_crypto_sec": round(time_secagg_client_s, 3),
            "secagg_server_unmask_sec": round(time_secagg_server_s, 3),
            "server_aggregation_sec": round(time_aggregation_s, 3),
        },
        "secagg_verification": (
            {
                "max_abs_error_worst": float(np.max(secagg_errors)),
                "mean_l2_error": float(np.mean(secagg_l2_errors)),
                "protocol_overhead_bytes_per_client": int(np.mean(secagg_overhead_bytes_list)),
            }
            if secagg_errors
            else None
        ),
        "train_temporal_filter_summary": train_temporal_summary,
        "inference_gating_stats": inference_gating_stats,
        "history": history,
    }
    return global_model, result
