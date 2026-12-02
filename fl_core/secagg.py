r"""
Dropout-Resilient Pairwise Secure Aggregation (SecAgg) Protocol.

Implements the Bonawitz et al. (ACM CCS 2017) single-server pairwise masking protocol
to rigorously address Reviewer 2 (#3-#4) and Reviewer 3 (#5-#6):

Threat Model:
  - Honest-but-curious central HEMS server (follows protocol, attempts to inspect individual
    client updates g_k / Delta w_k).
  - Up to t - 1 colluding clients (threshold t = ceil(0.6 * |S_t|), >= 2).
  - Client dropouts supported at any point after Round 1 key-share distribution as long as
    at least t clients survive Round 2.

Protocol Rounds:
  1. Key Agreement (X25519 ECDH): Each client u in S_t generates ephemeral keypair (sk_u, pk_u),
     publishes pk_u to server, and derives pairwise shared seeds s_{u,v} = HKDF(X25519(sk_u, pk_v)).
  2. Secret Sharing (Shamir over 256-bit prime field P_SHAMIR): Each client u creates
     (t, |S_t|)-threshold shares of (sk_u) and a random self-mask seed (b_u), distributing one
     share to each peer v via server relay (encrypted under pairwise key s_{u,v} in deployment).
  3. Masked Input Submission: Client u quantizes its weighted update vector x_u into fixed-point
     Z_Q^m (Q = 2^32) and submits:
       y_u = (x_u + PRG(b_u) + sum_{v > u} PRG(s_{u,v}) - sum_{v < u} PRG(s_{u,v})) mod Q
  4. Dropout-Resilient Unmasking:
     - Surviving clients U_t (|U_t| >= t) reveal shares of b_u for surviving u in U_t, and
       shares of sk_d for dropped clients d in S_t \ U_t.
     - Server reconstructs b_u (removing surviving self-masks) and sk_d (recomputing and
       cancelling pairwise masks involving dropped client d).
     - All surviving pairwise masks cancel algebraically to EXACT zero mod Q, yielding
       exact sum_{u in U_t} x_u without ever revealing any individual client's x_u!
"""

from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives import serialization

# Proven 521-bit Mersenne prime (strictly > any 256-bit key/seed with probability 1)
SHAMIR_PRIME: int = (1 << 521) - 1
# Fixed-point ring modulus Q = 2^32 (supports exact signed modular arithmetic via uint64)
RING_MODULUS: int = 1 << 32
FIXED_POINT_SCALE: float = 1e5  # 10^-5 precision (~1e-6 after averaging)


# ---------------------------------------------------------------------------
# Shamir's Secret Sharing over GF(SHAMIR_PRIME)
# ---------------------------------------------------------------------------

def _eval_poly(coeffs: Sequence[int], x: int, prime: int = SHAMIR_PRIME) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % prime
    return acc


def shamir_split(secret_int: int, threshold: int, num_shares: int) -> List[Tuple[int, int]]:
    """Split a 256-bit integer into `num_shares` shares with reconstruction threshold `threshold`."""
    if not (1 <= threshold <= num_shares):
        raise ValueError(f"Invalid Shamir parameters: t={threshold}, n={num_shares}")
    secret_int %= SHAMIR_PRIME
    coeffs = [secret_int] + [secrets.randbelow(SHAMIR_PRIME) for _ in range(threshold - 1)]
    return [(i, _eval_poly(coeffs, i)) for i in range(1, num_shares + 1)]


def shamir_reconstruct(shares: Sequence[Tuple[int, int]], prime: int = SHAMIR_PRIME) -> int:
    """Lagrange interpolation at x=0 over GF(prime)."""
    if len(shares) == 0:
        raise ValueError("Cannot reconstruct secret from 0 shares.")
    secret = 0
    for j, (xj, yj) in enumerate(shares):
        num = 1
        den = 1
        for m, (xm, _) in enumerate(shares):
            if m != j:
                num = (num * (-xm)) % prime
                den = (den * (xj - xm)) % prime
        lagrange = (num * pow(den, -1, prime)) % prime
        secret = (secret + yj * lagrange) % prime
    return secret


# ---------------------------------------------------------------------------
# Cryptographic PRG (SHAKE-256 XOF -> deterministic uint32 vector in Z_Q^m)
# ---------------------------------------------------------------------------

def prg_expand(seed_bytes: bytes, length: int, round_id: int) -> np.ndarray:
    """Expand a 32-byte cryptographic seed into `length` uniform uint32 values in Z_Q."""
    h = hashlib.shake_256()
    h.update(seed_bytes)
    h.update(round_id.to_bytes(8, "little"))
    raw = h.digest(length * 4)
    return np.frombuffer(raw, dtype=np.uint32).astype(np.uint64)


def derive_pairwise_seed(priv_key: X25519PrivateKey, peer_pub_bytes: bytes) -> bytes:
    """X25519 ECDH + SHA-256 key derivation."""
    peer_pub = X25519PublicKey.from_public_bytes(peer_pub_bytes)
    shared = priv_key.exchange(peer_pub)
    return hashlib.sha256(b"SecAda-FedHAR-SecAgg-v1|" + shared).digest()


def encode_fixed_point(vec: np.ndarray, scale: float = FIXED_POINT_SCALE) -> np.ndarray:
    """Encode FP32 vector into signed integer representation mapped into Z_Q (uint64)."""
    quant = np.rint(vec.astype(np.float64) * scale).astype(np.int64)
    return np.mod(quant, RING_MODULUS).astype(np.uint64)


def decode_fixed_point(ring_vec: np.ndarray, scale: float = FIXED_POINT_SCALE) -> np.ndarray:
    """Decode Z_Q (uint64) vector back to signed FP32 vector."""
    half = RING_MODULUS // 2
    signed = ring_vec.astype(np.int64)
    signed = np.where(signed >= half, signed - RING_MODULUS, signed)
    return (signed.astype(np.float64) / scale).astype(np.float32)


# ---------------------------------------------------------------------------
# SecAgg Client & Server Coordinator
# ---------------------------------------------------------------------------

@dataclass
class SecAggRoundStats:
    round_id: int
    total_selected: int
    surviving_clients: int
    dropped_clients: int
    threshold_t: int
    vector_dim: int
    client_crypto_time_ms: float
    server_unmask_time_ms: float
    protocol_overhead_bytes_per_client: int
    masked_payload_bytes_per_client: int
    max_abs_reconstruction_error: float
    l2_reconstruction_error: float

    def to_dict(self) -> Dict:
        return asdict(self)


class SecAggClientState:
    """Ephemeral per-round cryptographic state held locally on an edge client."""

    def __init__(self, client_idx: int, client_id: str) -> None:
        self.client_idx = client_idx
        self.client_id = client_id
        self.sk = X25519PrivateKey.generate()
        self.sk_bytes = self.sk.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        self.pk_bytes = self.sk.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.self_seed_bytes = secrets.token_bytes(32)
        self.received_sk_shares: Dict[int, Tuple[int, int]] = {}
        self.received_b_shares: Dict[int, Tuple[int, int]] = {}


def run_secagg_round(
    client_updates: Dict[str, np.ndarray],
    round_id: int,
    dropout_rate: float = 0.0,
    threshold_ratio: float = 0.6,
    rng: Optional[np.random.RandomState] = None,
    verify_exactness: bool = True,
) -> Tuple[np.ndarray, List[str], SecAggRoundStats]:
    """
    Execute one complete dropout-resilient pairwise SecAgg round across participating clients.

    Args:
        client_updates: mapping client_id -> weighted FP32 update vector (all same length m)
        round_id: monotonic round index (prevents mask reuse across rounds)
        dropout_rate: fraction of clients simulated to drop out BEFORE submitting masked updates
        threshold_ratio: Shamir reconstruction threshold ratio (t = max(2, ceil(threshold_ratio * n)))
        rng: optional RandomState for reproducible dropout simulation
        verify_exactness: if True, checks L2/max error against plaintext sum of surviving updates

    Returns:
        aggregated_sum: exact reconstructed sum of surviving clients' vectors (FP32, length m)
        surviving_ids: list of surviving client IDs included in the aggregate
        stats: timing, byte overhead, and exactness verification report
    """
    if rng is None:
        rng = np.random.RandomState(42 + round_id)

    client_ids = sorted(client_updates.keys())
    n = len(client_ids)
    if n < 2:
        raise ValueError(f"SecAgg requires at least 2 clients per round (got {n}).")

    vec_dim = int(len(next(iter(client_updates.values()))))
    t = max(2, int(np.ceil(threshold_ratio * n)))
    if t > n:
        t = n

    # ------------------------------------------------------------------
    # Round 1: Key generation & public key broadcast
    # ------------------------------------------------------------------
    t_client_start = time.perf_counter()
    states: Dict[int, SecAggClientState] = {
        idx: SecAggClientState(idx, cid) for idx, cid in enumerate(client_ids)
    }
    pub_keys = {idx: st.pk_bytes for idx, st in states.items()}

    # ------------------------------------------------------------------
    # Round 2: Shamir secret sharing of sk_u and self-mask seed b_u
    # ------------------------------------------------------------------
    for u_idx, st in states.items():
        sk_int = int.from_bytes(st.sk_bytes, "big")
        b_int = int.from_bytes(st.self_seed_bytes, "big")
        sk_shares = shamir_split(sk_int, threshold=t, num_shares=n)
        b_shares = shamir_split(b_int, threshold=t, num_shares=n)
        for v_idx in range(n):
            states[v_idx].received_sk_shares[u_idx] = sk_shares[v_idx]
            states[v_idx].received_b_shares[u_idx] = b_shares[v_idx]

    # Simulate client dropouts before masked-input submission (respecting >= t survivors)
    max_drops = n - t
    n_drops = min(max_drops, int(np.floor(dropout_rate * n)))
    if n_drops > 0:
        dropped_indices = set(int(i) for i in rng.choice(n, size=n_drops, replace=False))
    else:
        dropped_indices = set()
    surviving_indices = [i for i in range(n) if i not in dropped_indices]

    # ------------------------------------------------------------------
    # Round 3: Surviving clients compute pairwise + self masked inputs
    # ------------------------------------------------------------------
    masked_submissions: Dict[int, np.ndarray] = {}
    for u_idx in surviving_indices:
        st = states[u_idx]
        x_u = encode_fixed_point(client_updates[st.client_id])
        mask_total = prg_expand(st.self_seed_bytes, vec_dim, round_id)

        for v_idx in range(n):
            if v_idx == u_idx:
                continue
            s_uv = derive_pairwise_seed(st.sk, pub_keys[v_idx])
            p_uv = prg_expand(s_uv, vec_dim, round_id)
            if v_idx > u_idx:
                mask_total = (mask_total + p_uv) % RING_MODULUS
            else:
                mask_total = (mask_total - p_uv) % RING_MODULUS

        masked_submissions[u_idx] = (x_u + mask_total) % RING_MODULUS

    t_client_total_ms = (time.perf_counter() - t_client_start) * 1000.0
    avg_client_crypto_ms = t_client_total_ms / max(1, len(surviving_indices))

    # ------------------------------------------------------------------
    # Round 4: Server unmasking using surviving clients' Shamir shares
    # ------------------------------------------------------------------
    t_server_start = time.perf_counter()
    agg_ring = np.zeros(vec_dim, dtype=np.uint64)
    for y_u in masked_submissions.values():
        agg_ring = (agg_ring + y_u) % RING_MODULUS

    # 4a. Reconstruct and subtract self-masks b_u for surviving clients
    for u_idx in surviving_indices:
        shares_b = [states[v_idx].received_b_shares[u_idx] for v_idx in surviving_indices[:t]]
        rec_b_int = shamir_reconstruct(shares_b)
        rec_b_bytes = rec_b_int.to_bytes(32, "big")
        self_mask = prg_expand(rec_b_bytes, vec_dim, round_id)
        agg_ring = (agg_ring - self_mask) % RING_MODULUS

    # 4b. Reconstruct sk_d for each dropped client d and cancel its pairwise masks with survivors
    for d_idx in dropped_indices:
        shares_sk = [states[v_idx].received_sk_shares[d_idx] for v_idx in surviving_indices[:t]]
        rec_sk_int = shamir_reconstruct(shares_sk)
        rec_sk_bytes = rec_sk_int.to_bytes(32, "big")
        rec_sk = X25519PrivateKey.from_private_bytes(rec_sk_bytes)

        for u_idx in surviving_indices:
            s_du = derive_pairwise_seed(rec_sk, pub_keys[u_idx])
            p_du = prg_expand(s_du, vec_dim, round_id)
            # Survivor u added +p if d > u, or -p if d < u; server subtracts survivor's term
            if d_idx > u_idx:
                agg_ring = (agg_ring - p_du) % RING_MODULUS
            else:
                agg_ring = (agg_ring + p_du) % RING_MODULUS

    aggregated_sum = decode_fixed_point(agg_ring)
    server_unmask_ms = (time.perf_counter() - t_server_start) * 1000.0

    # ------------------------------------------------------------------
    # Exactness & protocol byte-overhead accounting
    # ------------------------------------------------------------------
    surviving_ids = [client_ids[i] for i in surviving_indices]
    max_err = 0.0
    l2_err = 0.0
    if verify_exactness:
        plaintext_sum = np.sum([client_updates[cid] for cid in surviving_ids], axis=0, dtype=np.float64)
        diff = np.abs(aggregated_sum.astype(np.float64) - plaintext_sum)
        max_err = float(np.max(diff))
        l2_err = float(np.linalg.norm(diff))

    # Protocol metadata per client:
    #   - 32 B X25519 public key
    #   - (n - 1) pairs of 32 B Shamir shares (sk + b) + 4 B index = 68 * (n - 1) B
    #   - Unmasking response: n * 36 B
    protocol_overhead = 32 + 68 * (n - 1) + 36 * n
    masked_payload = vec_dim * 4  # uint32 ring elements

    stats = SecAggRoundStats(
        round_id=round_id,
        total_selected=n,
        surviving_clients=len(surviving_indices),
        dropped_clients=len(dropped_indices),
        threshold_t=t,
        vector_dim=vec_dim,
        client_crypto_time_ms=round(avg_client_crypto_ms, 3),
        server_unmask_time_ms=round(server_unmask_ms, 3),
        protocol_overhead_bytes_per_client=protocol_overhead,
        masked_payload_bytes_per_client=masked_payload,
        max_abs_reconstruction_error=max_err,
        l2_reconstruction_error=l2_err,
    )
    return aggregated_sum, surviving_ids, stats
