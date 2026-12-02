"""
Server-side Pairwise SecAgg Round Coordinator (X25519 + Shamir Dropout Recovery).
"""

from __future__ import annotations

import base64
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from fl_core.secagg import (
    RING_MODULUS,
    decode_fixed_point,
    derive_pairwise_seed,
    prg_expand,
    shamir_reconstruct,
)


class SecAggRoundSession:
    """Tracks one multi-client SecAgg round with threshold dropout recovery."""

    def __init__(self, round_id: int, vector_dim: int, min_clients: int = 2, threshold_ratio: float = 0.6) -> None:
        self.round_id = round_id
        self.vector_dim = vector_dim
        self.min_clients = max(2, min_clients)
        self.threshold_ratio = threshold_ratio
        self.pub_keys: Dict[str, bytes] = {}
        self.client_order: List[str] = []
        self.masked_vectors: Dict[str, np.ndarray] = {}
        self.sample_counts: Dict[str, int] = {}
        # Relay buffers: target_client -> list of (share_x, share_y)
        self.b_shares_revealed: Dict[str, List[Tuple[int, int]]] = {}
        self.sk_shares_revealed: Dict[str, List[Tuple[int, int]]] = {}

    def register_client(self, client_id: str, pubkey_b64: str) -> Dict:
        pk = base64.b64decode(pubkey_b64)
        if len(pk) != 32:
            raise ValueError("X25519 public key must be exactly 32 raw bytes.")
        self.pub_keys[client_id] = pk
        self.client_order = sorted(self.pub_keys.keys())
        return {
            "round_id": self.round_id,
            "registered_clients": len(self.pub_keys),
            "threshold_t": self.threshold_t(),
            "peer_pubkeys_b64": {
                cid: base64.b64encode(raw).decode("ascii") for cid, raw in self.pub_keys.items()
            },
        }

    def threshold_t(self) -> int:
        n = len(self.pub_keys)
        return min(n, max(2, int(np.ceil(self.threshold_ratio * max(n, self.min_clients)))))

    def submit_masked_update(self, client_id: str, masked_ring_b64: str, num_samples: int) -> Dict:
        if client_id not in self.pub_keys:
            raise ValueError(f"Client {client_id} is not registered in round {self.round_id}.")
        raw = base64.b64decode(masked_ring_b64)
        vec = np.frombuffer(raw, dtype=np.uint32).astype(np.uint64)
        if vec.size != self.vector_dim:
            raise ValueError(f"Expected masked vector length {self.vector_dim}, got {vec.size}.")
        self.masked_vectors[client_id] = vec
        self.sample_counts[client_id] = int(num_samples)
        return {
            "round_id": self.round_id,
            "submitted_clients": len(self.masked_vectors),
            "surviving_ids": sorted(self.masked_vectors.keys()),
            "dropped_ids": sorted(set(self.pub_keys.keys()) - set(self.masked_vectors.keys())),
            "ready_for_unmask": len(self.masked_vectors) >= self.threshold_t(),
        }

    def submit_unmask_shares(
        self,
        b_shares: Dict[str, Tuple[int, int]],
        sk_shares: Dict[str, Tuple[int, int]],
    ) -> None:
        for cid, share in b_shares.items():
            self.b_shares_revealed.setdefault(cid, []).append((int(share[0]), int(share[1])))
        for cid, share in sk_shares.items():
            self.sk_shares_revealed.setdefault(cid, []).append((int(share[0]), int(share[1])))

    def finalize_unmask(self) -> Tuple[np.ndarray, int, float]:
        """Reconstruct exact weighted sum of surviving clients' updates and return (avg_delta, total_n, ms)."""
        t0 = time.perf_counter()
        t = self.threshold_t()
        surviving = sorted(self.masked_vectors.keys())
        dropped = sorted(set(self.pub_keys.keys()) - set(surviving))
        if len(surviving) < t:
            raise RuntimeError(f"Insufficient surviving clients ({len(surviving)} < threshold {t}).")

        idx_map = {cid: idx for idx, cid in enumerate(self.client_order)}
        agg_ring = np.zeros(self.vector_dim, dtype=np.uint64)
        for cid in surviving:
            agg_ring = (agg_ring + self.masked_vectors[cid]) % RING_MODULUS

        # Remove self-masks of survivors
        for cid in surviving:
            shares = self.b_shares_revealed.get(cid, [])
            if len(shares) < t:
                raise RuntimeError(f"Missing self-mask shares for surviving client {cid} ({len(shares)}/{t}).")
            b_bytes = shamir_reconstruct(shares[:t]).to_bytes(32, "big")
            agg_ring = (agg_ring - prg_expand(b_bytes, self.vector_dim, self.round_id)) % RING_MODULUS

        # Remove pairwise masks involving dropped clients
        for d_cid in dropped:
            shares = self.sk_shares_revealed.get(d_cid, [])
            if len(shares) < t:
                raise RuntimeError(f"Missing recovery key shares for dropped client {d_cid} ({len(shares)}/{t}).")
            sk_bytes = shamir_reconstruct(shares[:t]).to_bytes(32, "big")
            rec_sk = X25519PrivateKey.from_private_bytes(sk_bytes)
            d_idx = idx_map[d_cid]
            for u_cid in surviving:
                u_idx = idx_map[u_cid]
                s_du = derive_pairwise_seed(rec_sk, self.pub_keys[u_cid])
                p_du = prg_expand(s_du, self.vector_dim, self.round_id)
                if d_idx > u_idx:
                    agg_ring = (agg_ring - p_du) % RING_MODULUS
                else:
                    agg_ring = (agg_ring + p_du) % RING_MODULUS

        total_samples = sum(self.sample_counts[cid] for cid in surviving)
        sum_vec = decode_fixed_point(agg_ring)
        avg_vec = sum_vec / max(1.0, float(total_samples))
        unmask_ms = (time.perf_counter() - t0) * 1000.0
        return avg_vec, total_samples, unmask_ms
