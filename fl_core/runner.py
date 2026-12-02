"""
Master Reproducible Experiment Runner for SecAda-FedHAR.

Runs all required benchmark suites across UCI HAR (raw 9-ch) and MotionSense (raw 9-ch),
saves structured JSON artifacts to `results/`, and exports the trained TorchScript mobile
model + exact per-channel normalization statistics for Android deployment.

Usage:
  python -m fl_core.runner --dataset uci_har --mode quick --output results/
  python -m fl_core.runner --dataset both --mode full --output results/
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from fl_core.algorithms.trainers import (
    FLConfig,
    train_centralized,
    train_federated,
    train_local_only,
)
from fl_core.datasets.motionsense import load_motionsense_raw
from fl_core.datasets.uci_har import HARDatasetSplit, load_uci_har_raw
from fl_core.partitioning import (
    compute_heterogeneity_stats,
    partition_dirichlet,
    partition_natural_subjects,
)
from fl_core.temporal_filter import TemporalSimilarityFilter


def _aggregate_seeds(runs: List[Dict]) -> Dict:
    accs = [r["test_metrics"]["accuracy"] for r in runs]
    f1s = [r["test_metrics"]["macro_f1"] for r in runs]
    return {
        "num_seeds": len(runs),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "runs": runs,
    }


def export_mobile_bundle(
    model: torch.nn.Module,
    split: HARDatasetSplit,
    out_dir: Path,
    tag: str,
) -> Dict:
    """Export TorchScript model (.ptl/.pt) + exact normalization parameters for Android & API."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, split.X_train.shape[1], split.X_train.shape[2])
    ts_path = out_dir / f"harnet1d_{tag}.pt"
    ptl_path = out_dir / f"harnet1d_{tag}.ptl"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(model_cpu, dummy)
        traced.save(str(ts_path))
        try:
            traced._save_for_lite_interpreter(str(ptl_path))
            ptl_size = ptl_path.stat().st_size
        except Exception:
            ptl_size = 0

    norm_path = out_dir / f"harnet1d_{tag}_norm.json"
    norm_payload = {
        "dataset": split.dataset_name,
        "class_names": split.class_names,
        "channel_mean": split.channel_mean.squeeze().tolist(),
        "channel_std": split.channel_std.squeeze().tolist(),
        "input_shape": [1, int(split.X_train.shape[1]), int(split.X_train.shape[2])],
        "torchscript_bytes": ts_path.stat().st_size,
        "torchscript_lite_bytes": ptl_size,
    }
    norm_path.write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")
    return norm_payload


def run_dataset_suite(
    dataset_name: str,
    mode: str,
    output_dir: Path,
    data_dir: str | None = None,
) -> Dict:
    print(f"\n==================== RUNNING SUITE: {dataset_name} ({mode}) ====================")
    if dataset_name == "uci_har":
        split = load_uci_har_raw(dataset_path=data_dir)
    elif dataset_name == "motionsense":
        split = load_motionsense_raw(dataset_path=data_dir, auto_download=True)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    seeds = [42] if mode == "quick" else [42, 123, 2025]
    num_rounds = 15 if mode == "quick" else 60
    cent_epochs = 20 if mode == "quick" else 80
    local_only_epochs = 15 if mode == "quick" else 40
    clients_per_round = 8

    natural_clients = partition_natural_subjects(split.X_train, split.y_train, split.subjects_train)
    nat_stats = compute_heterogeneity_stats(natural_clients, len(split.class_names))

    dir05_clients = partition_dirichlet(
        split.X_train, split.y_train, num_clients=len(natural_clients), beta=0.5, seed=42
    )
    dir05_stats = compute_heterogeneity_stats(dir05_clients, len(split.class_names))

    dir01_clients = partition_dirichlet(
        split.X_train, split.y_train, num_clients=len(natural_clients), beta=0.1, seed=42
    )
    dir01_stats = compute_heterogeneity_stats(dir01_clients, len(split.class_names))

    # ------------------------------------------------------------------
    # Suite A: Main Baseline Comparison (Natural Subject Non-IID)
    # ------------------------------------------------------------------
    print("[Suite A] Main baselines on natural subject non-IID...")
    cent_runs, local_runs = [], []
    fedavg_runs, fedprox_runs, fedper_runs, secada_runs = [], [], [], []
    exported_model = None

    for seed in seeds:
        _, r_cent = train_centralized(split, epochs=cent_epochs, seed=seed)
        cent_runs.append(r_cent)

        r_loc = train_local_only(split, natural_clients, epochs=local_only_epochs, seed=seed)
        local_runs.append(r_loc)

        _, r_avg = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="fedavg",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                seed=seed,
            ),
        )
        fedavg_runs.append(r_avg)

        _, r_prox = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="fedprox",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                prox_mu=0.01,
                seed=seed,
            ),
        )
        fedprox_runs.append(r_prox)

        _, r_per = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="fedper",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                seed=seed,
            ),
        )
        fedper_runs.append(r_per)

        m_secada, r_secada = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="secada_fedhar",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                prox_mu=0.01,
                use_temporal_filter=True,
                temporal_threshold=0.98,
                compression_mode="shared_subspace",
                keep_ratio=0.50,
                quant_bits=16,
                use_secagg=True,
                dropout_rate=0.0,
                seed=seed,
            ),
        )
        secada_runs.append(r_secada)
        if exported_model is None:
            exported_model = m_secada

    export_info = export_mobile_bundle(exported_model, split, output_dir / "models", dataset_name)

    # ------------------------------------------------------------------
    # Suite B: Non-IID Dirichlet Skew & Client Dropout Stress Tests
    # ------------------------------------------------------------------
    print("[Suite B] Non-IID Dirichlet skew & dropout resilience tests...")
    noniid_results = {}
    for tag, part_clients in [("dirichlet_0.5", dir05_clients), ("dirichlet_0.1", dir01_clients)]:
        noniid_results[tag] = {}
        for mname, cfg_obj in [
            ("fedavg", FLConfig(method="fedavg", num_rounds=num_rounds, clients_per_round=clients_per_round, seed=42)),
            ("fedprox", FLConfig(method="fedprox", num_rounds=num_rounds, clients_per_round=clients_per_round, prox_mu=0.05, seed=42)),
            (
                "secada_fedhar",
                FLConfig(
                    method="secada_fedhar",
                    num_rounds=num_rounds,
                    clients_per_round=clients_per_round,
                    prox_mu=0.05,
                    use_temporal_filter=True,
                    temporal_threshold=0.98,
                    compression_mode="shared_subspace",
                    keep_ratio=0.50,
                    quant_bits=16,
                    use_secagg=True,
                    dropout_rate=0.0,
                    seed=42,
                ),
            ),
        ]:
            _, res = train_federated(split, part_clients, cfg_obj)
            noniid_results[tag][mname] = res

    dropout_results = {}
    for drop_rate in [0.0, 0.1, 0.25]:
        _, res_d = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="secada_fedhar",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                prox_mu=0.01,
                use_temporal_filter=True,
                temporal_threshold=0.98,
                compression_mode="shared_subspace",
                keep_ratio=0.50,
                quant_bits=16,
                use_secagg=True,
                dropout_rate=drop_rate,
                seed=42,
            ),
        )
        dropout_results[f"dropout_{int(drop_rate * 100)}pct"] = res_d

    # ------------------------------------------------------------------
    # Suite C: Component-by-Component Ablation & Compression Pareto Curve
    # ------------------------------------------------------------------
    print("[Suite C] Ablation studies & Pareto sweeps...")
    ablation_configs = {
        "base_fedavg": FLConfig(method="fedavg", num_rounds=num_rounds, clients_per_round=clients_per_round, seed=42),
        "plus_temporal_0.98": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            use_temporal_filter=True, temporal_threshold=0.98, seed=42
        ),
        "plus_shared_subspace_50pct": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            compression_mode="shared_subspace", keep_ratio=0.50, quant_bits=16, seed=42
        ),
        "plus_ef_topk_25pct_tls_only": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            compression_mode="ef_topk", keep_ratio=0.25, quant_bits=8, use_secagg=False, seed=42
        ),
        "plus_secagg_only": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            use_secagg=True, seed=42
        ),
        "full_secada_fedhar": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            prox_mu=0.01, use_temporal_filter=True, temporal_threshold=0.98,
            compression_mode="shared_subspace", keep_ratio=0.50, quant_bits=16,
            use_secagg=True, seed=42
        ),
        "full_minus_temporal": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            prox_mu=0.01, use_temporal_filter=False,
            compression_mode="shared_subspace", keep_ratio=0.50, quant_bits=16,
            use_secagg=True, seed=42
        ),
        "full_minus_compression": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            prox_mu=0.01, use_temporal_filter=True, temporal_threshold=0.98,
            compression_mode="none", keep_ratio=1.0, quant_bits=32,
            use_secagg=True, seed=42
        ),
        "full_minus_secagg": FLConfig(
            method="secada_fedhar", num_rounds=num_rounds, clients_per_round=clients_per_round,
            prox_mu=0.01, use_temporal_filter=True, temporal_threshold=0.98,
            compression_mode="shared_subspace", keep_ratio=0.50, quant_bits=16,
            use_secagg=False, seed=42
        ),
    }

    ablation_results = {}
    for name, acfg in ablation_configs.items():
        _, ares = train_federated(split, natural_clients, acfg)
        ablation_results[name] = ares

    # Pareto Sweep over keep_ratio (Shared Subspace + SecAgg AND EF-Top-k TLS-only)
    pareto_shared_secagg = {}
    for q in [1.0, 0.50, 0.25, 0.10]:
        _, pres = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="secada_fedhar",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                prox_mu=0.01,
                compression_mode="shared_subspace",
                keep_ratio=q,
                quant_bits=16,
                use_secagg=True,
                seed=42,
            ),
        )
        pareto_shared_secagg[f"q_{int(q * 100)}pct"] = pres

    pareto_ef_topk = {}
    for q in [1.0, 0.50, 0.25, 0.10]:
        _, pres = train_federated(
            split,
            natural_clients,
            FLConfig(
                method="secada_fedhar",
                num_rounds=num_rounds,
                clients_per_round=clients_per_round,
                prox_mu=0.01,
                compression_mode="ef_topk",
                keep_ratio=q,
                quant_bits=8,
                use_secagg=False,
                seed=42,
            ),
        )
        pareto_ef_topk[f"q_{int(q * 100)}pct"] = pres

    # Temporal Filter Threshold Sensitivity Sweep (per-activity retention & transition F1)
    temporal_sweep = {}
    for tau in [0.90, 0.95, 0.98, 0.99]:
        tf = TemporalSimilarityFilter(threshold=tau, max_consecutive_skip=10)
        _, rep = tf.filter_sequence(split.X_test, split.y_test, class_names=split.class_names)
        temporal_sweep[f"tau_{tau:.2f}"] = rep.to_dict()

    summary_payload = {
        "dataset_metadata": split.metadata(),
        "partition_heterogeneity": {
            "natural_subjects": nat_stats,
            "dirichlet_0.5": dir05_stats,
            "dirichlet_0.1": dir01_stats,
        },
        "mobile_export": export_info,
        "suite_a_main_comparison": {
            "centralized_dl": _aggregate_seeds(cent_runs),
            "local_only": _aggregate_seeds(local_runs),
            "fedavg": _aggregate_seeds(fedavg_runs),
            "fedprox": _aggregate_seeds(fedprox_runs),
            "fedper": _aggregate_seeds(fedper_runs),
            "secada_fedhar": _aggregate_seeds(secada_runs),
        },
        "suite_b_noniid_stress": noniid_results,
        "suite_b_dropout_resilience": dropout_results,
        "suite_c_ablations": ablation_results,
        "suite_c_pareto_shared_secagg": pareto_shared_secagg,
        "suite_c_pareto_ef_topk_tls": pareto_ef_topk,
        "suite_c_temporal_threshold_sweep": temporal_sweep,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{dataset_name}_summary.json"
    out_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[Saved] {out_file}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SecAda-FedHAR reproducible benchmarks.")
    parser.add_argument("--dataset", choices=["uci_har", "motionsense", "both"], default="uci_har")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    out = Path(args.output)
    targets = ["uci_har", "motionsense"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        run_dataset_suite(ds, mode=args.mode, output_dir=out, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
