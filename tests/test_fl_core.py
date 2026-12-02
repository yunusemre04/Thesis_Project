"""Automated unit & invariant verification tests for fl_core."""

import numpy as np
import pytest
import torch

from fl_core.algorithms.trainers import FLConfig, train_federated
from fl_core.compression import (
    AdaptiveUpdateCompressor,
    flatten_state_dict,
    generate_shared_subspace_indices,
    unflatten_to_state_dict,
)
from fl_core.models import HARNet1D, summarize_model
from fl_core.partitioning import compute_heterogeneity_stats, partition_dirichlet
from fl_core.secagg import run_secagg_round, shamir_reconstruct, shamir_split
from fl_core.temporal_filter import TemporalSimilarityFilter


def test_harnet1d_exact_param_accounting():
    model = HARNet1D(in_channels=9, num_classes=6)
    summary = summarize_model(model, input_shape=(1, 9, 128))
    # 32*9*5 + 64 + 64*32*5 + 128 + 96*64*3 + 192 + 64*96 + 64 + 6*64 + 6 = 37,094
    assert summary.trainable_params == 37094
    assert summary.non_trainable_params == 0
    assert summary.fp32_bytes == 37094 * 4
    out = model(torch.randn(4, 9, 128))
    assert out.shape == (4, 6)


def test_flatten_unflatten_roundtrip():
    model = HARNet1D()
    sd = model.state_dict()
    flat, meta = flatten_state_dict(sd)
    restored = unflatten_to_state_dict(flat, meta, sd)
    for k in sd:
        assert torch.allclose(sd[k], restored[k])


def test_compression_shared_subspace_and_ef_topk():
    rng = np.random.RandomState(0)
    delta = rng.randn(37094).astype(np.float32) * 0.05

    # Shared subspace 50% + INT16
    shared_idx = generate_shared_subspace_indices(37094, keep_ratio=0.5, round_idx=1)
    comp_ss = AdaptiveUpdateCompressor(37094, mode="shared_subspace", keep_ratio=0.5, bits=16)
    wire, recon, metrics = comp_ss.compress("c1", delta, shared_indices=shared_idx)
    deq = comp_ss.decompress(wire, shared_indices=shared_idx)
    assert np.allclose(recon, deq, atol=1e-6)
    assert metrics.compressed_bytes < metrics.uncompressed_bytes * 0.40

    # EF-Top-k 25% + INT8
    comp_tk = AdaptiveUpdateCompressor(37094, mode="ef_topk", keep_ratio=0.25, bits=8)
    wire2, recon2, metrics2 = comp_tk.compress("c1", delta)
    deq2 = comp_tk.decompress(wire2)
    assert np.allclose(recon2, deq2, atol=1e-6)
    assert metrics2.compressed_bytes < metrics2.uncompressed_bytes * 0.25


def test_shamir_secret_sharing_exact_recovery():
    secret = int.from_bytes(b"\xab" * 32, "big")
    shares = shamir_split(secret, threshold=5, num_shares=8)
    rec = shamir_reconstruct(shares[:5])
    assert rec == secret
    rec2 = shamir_reconstruct([shares[0], shares[2], shares[4], shares[6], shares[7]])
    assert rec2 == secret


@pytest.mark.parametrize("dropout_rate", [0.0, 0.2, 0.35])
def test_secagg_exact_cancellation_under_dropouts(dropout_rate):
    rng = np.random.RandomState(7)
    updates = {f"c{i}": rng.randn(5000).astype(np.float32) * 0.1 for i in range(10)}
    agg_sum, survivors, stats = run_secagg_round(
        updates, round_id=3, dropout_rate=dropout_rate, threshold_ratio=0.6, rng=rng
    )
    plaintext_sum = np.sum([updates[cid] for cid in survivors], axis=0)
    assert len(survivors) >= stats.threshold_t
    assert stats.max_abs_reconstruction_error < 1e-4
    assert np.allclose(agg_sum, plaintext_sum, atol=1e-4)


def test_temporal_similarity_filter_transitions():
    # Construct synthetic stream: 30 static windows of class 0, then 30 dynamic windows of class 1
    rng = np.random.RandomState(1)
    static_block = np.ones((30, 9, 128), dtype=np.float32) * 0.2 + rng.randn(30, 9, 128).astype(np.float32) * 0.005
    dynamic_block = rng.randn(30, 9, 128).astype(np.float32) * 1.5
    X = np.concatenate([static_block, dynamic_block], axis=0)
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)

    tf = TemporalSimilarityFilter(threshold=0.98, max_consecutive_skip=10)
    keep_mask, report = tf.filter_sequence(X, y, class_names=["SITTING", "WALKING"])
    assert report.dropped_windows > 15
    assert report.transition_total == 1
    assert keep_mask[30]  # Transition at index 30 must be caught immediately!


def test_dirichlet_partitioning_and_incompatibility_guard():
    rng = np.random.RandomState(42)
    X = rng.randn(600, 9, 128).astype(np.float32)
    y = np.repeat(np.arange(6), 100).astype(np.int64)
    clients = partition_dirichlet(X, y, num_clients=6, beta=0.3, min_samples_per_client=10, seed=42)
    stats = compute_heterogeneity_stats(clients, num_classes=6)
    assert stats["num_clients"] == 6
    assert stats["mean_tv_distance"] > 0.1

    # Incompatible combination guard (ef_topk + secagg must raise ValueError)
    from fl_core.datasets.uci_har import HARDatasetSplit

    dummy_split = HARDatasetSplit(
        dataset_name="dummy",
        X_train=X[:400], y_train=y[:400], subjects_train=np.ones(400, dtype=np.int64),
        X_val=X[400:500], y_val=y[400:500], subjects_val=np.full(100, 2, dtype=np.int64),
        X_test=X[500:], y_test=y[500:], subjects_test=np.full(100, 3, dtype=np.int64),
        class_names=[f"C{i}" for i in range(6)],
        channel_mean=np.zeros((1, 9, 1), dtype=np.float32),
        channel_std=np.ones((1, 9, 1), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Technical incompatibility"):
        train_federated(
            dummy_split,
            clients,
            FLConfig(compression_mode="ef_topk", use_secagg=True, num_rounds=1),
        )
