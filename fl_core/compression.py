"""
Real Communication Compression & Exact Serialized Payload Accounting for FL.

Addresses Reviewer 1 #1 and Reviewer 2 #8 rigorously:
  - Operates on actual flattened model parameter deltas (Delta w_k in R^P).
  - Measures exact uncompressed FP32 bytes (P * 4) AND exact compressed wire bytes
    including header metadata, indices (when sparse), quantized payload, and zlib framing.
  - Supports TWO well-defined regimes and explicitly handles SecAgg compatibility:
      1. `shared_subspace` (SecAgg-compatible):
         Server broadcasts a deterministic round-specific coordinate subset I_t of size
         m = ceil(q * P) (e.g., importance-guided or rotating block-coordinate mask).
         Every client updates & transmits the SAME m coordinates (quantized to INT8/INT16),
         so pairwise additive SecAgg masks cancel to EXACT zero while reducing uplink payload
         proportionally to q and bitwidth!
      2. `ef_topk` (TLS-only / non-SecAgg):
         Client-specific Error-Feedback Top-k sparsification + INT8 quantization + zlib.
         Note: Because active index sets I_k differ across clients, uncoordinated Top-k is
         mathematically incompatible with additive pairwise zero-sum masking (analyzed in paper).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> Tuple[np.ndarray, List[Tuple[str, Tuple[int, ...], int]]]:
    """Flatten floating-point model tensors into a single contiguous FP32 1D numpy vector."""
    arrays = []
    meta = []
    for k, v in state_dict.items():
        if v.is_floating_point():
            arr = v.detach().cpu().numpy().astype(np.float32).ravel()
            arrays.append(arr)
            meta.append((k, tuple(v.shape), arr.size))
    return np.concatenate(arrays, axis=0), meta


def unflatten_to_state_dict(
    flat: np.ndarray,
    meta: List[Tuple[str, Tuple[int, ...], int]],
    template: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Reconstruct state_dict from a flattened FP32 vector using saved shape metadata."""
    out = {k: v.clone() for k, v in template.items()}
    cursor = 0
    for k, shape, size in meta:
        chunk = flat[cursor : cursor + size].reshape(shape)
        out[k] = torch.from_numpy(chunk.copy()).to(template[k].dtype)
        cursor += size
    return out


@dataclass
class CompressionMetrics:
    mode: str
    keep_ratio: float
    bits: int
    total_params: int
    transmitted_params: int
    uncompressed_bytes: int
    compressed_bytes: int
    reduction_pct: float
    reconstruction_rmse: float

    def to_dict(self) -> Dict:
        return asdict(self)


def generate_shared_subspace_indices(
    total_params: int,
    keep_ratio: float,
    round_idx: int,
    importance_scores: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a server-coordinated shared parameter coordinate subset I_t of size m = ceil(q * P).

    Because the server broadcasts only a 4-byte seed (or rotating block offset) when
    importance_scores is None, downlink mask overhead is negligible (4 bytes) and every
    client operates on the EXACT same coordinate subset I_t — enabling exact SecAgg cancellation!
    """
    if keep_ratio >= 1.0:
        return np.arange(total_params, dtype=np.uint32)

    m = max(1, int(np.ceil(total_params * keep_ratio)))
    if importance_scores is not None:
        # Top-m coordinates by previous global update magnitude (shared across all clients)
        idx = np.argpartition(np.abs(importance_scores), -m)[-m:]
        return np.sort(idx.astype(np.uint32))

    # Rotating pseudo-random coordinate coverage so every parameter is updated uniformly
    rng = np.random.RandomState(seed + round_idx * 9973)
    idx = rng.choice(total_params, size=m, replace=False)
    return np.sort(idx.astype(np.uint32))


def quantize_symmetric(values: np.ndarray, bits: int = 8) -> Tuple[np.ndarray, float]:
    """Symmetric uniform quantization to int8 or int16 (or passthrough fp32)."""
    if bits == 32:
        return values.astype(np.float32), 1.0
    if bits == 16:
        max_abs = float(np.max(np.abs(values))) + 1e-12
        qmax = 32767.0
        scale = max_abs / qmax
        q = np.clip(np.round(values / scale), -qmax, qmax).astype(np.int16)
        return q, scale
    if bits == 8:
        max_abs = float(np.max(np.abs(values))) + 1e-12
        qmax = 127.0
        scale = max_abs / qmax
        q = np.clip(np.round(values / scale), -qmax, qmax).astype(np.int8)
        return q, scale
    raise ValueError(f"Unsupported bitwidth: {bits}. Choose from 8, 16, 32.")


def dequantize_symmetric(q: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    if bits == 32:
        return q.astype(np.float32)
    return q.astype(np.float32) * float(scale)


class AdaptiveUpdateCompressor:
    """
    Stateful per-client compressor with Error Feedback (EF) so dropped coordinates
    are accumulated locally and transmitted in subsequent rounds.
    """

    def __init__(
        self,
        total_params: int,
        mode: str = "shared_subspace",
        keep_ratio: float = 1.0,
        bits: int = 32,
        use_error_feedback: bool = True,
        use_zlib: bool = True,
    ) -> None:
        if mode not in ("none", "shared_subspace", "ef_topk"):
            raise ValueError(f"Unknown compression mode: {mode}")
        self.total_params = int(total_params)
        self.mode = mode
        self.keep_ratio = float(keep_ratio)
        self.bits = int(bits)
        self.use_error_feedback = bool(use_error_feedback)
        self.use_zlib = bool(use_zlib)
        self.residuals: Dict[str, np.ndarray] = {}

    def compress(
        self,
        client_id: str,
        delta: np.ndarray,
        shared_indices: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, np.ndarray, CompressionMetrics]:
        """
        Compress a client's parameter delta vector into an actual serialized wire payload.

        Returns:
            payload_bytes: exact serialized bytes ready for HTTP/socket upload
            reconstructed_delta: exact dense FP32 delta reconstructed at server (length P)
            metrics: verified byte sizes & compression ratio
        """
        delta = delta.astype(np.float32, copy=True)
        uncompressed_bytes = delta.size * 4

        if self.mode == "none" or (self.keep_ratio >= 1.0 and self.bits == 32):
            raw = delta.tobytes()
            payload = zlib.compress(raw, level=6) if self.use_zlib else raw
            # Header: mode(1B) + bits(1B) + P(4B)
            header = struct.pack("<BBI", 0, 32, delta.size)
            wire = header + payload
            metrics = CompressionMetrics(
                mode="none",
                keep_ratio=1.0,
                bits=32,
                total_params=delta.size,
                transmitted_params=delta.size,
                uncompressed_bytes=uncompressed_bytes,
                compressed_bytes=len(wire),
                reduction_pct=round((1.0 - len(wire) / uncompressed_bytes) * 100.0, 2),
                reconstruction_rmse=0.0,
            )
            return wire, delta, metrics

        # Apply error feedback residual from previous rounds
        if self.use_error_feedback and client_id in self.residuals:
            corrected = delta + self.residuals[client_id]
        else:
            corrected = delta.copy()

        if self.mode == "shared_subspace":
            if shared_indices is None:
                shared_indices = np.arange(delta.size, dtype=np.uint32)
            sub_vals = corrected[shared_indices]
            q_vals, scale = quantize_symmetric(sub_vals, bits=self.bits)
            deq_sub = dequantize_symmetric(q_vals, scale, bits=self.bits)

            reconstructed = np.zeros_like(delta)
            reconstructed[shared_indices] = deq_sub

            if self.use_error_feedback:
                self.residuals[client_id] = corrected - reconstructed

            # Wire format: mode(1B)=1, bits(1B), m(4B), scale(4B) + quantized values
            # (Indices are NOT sent on uplink because server already knows shared_indices via round seed!)
            header = struct.pack("<BBIf", 1, self.bits, len(shared_indices), float(scale))
            body = q_vals.tobytes()
            if self.use_zlib:
                body = zlib.compress(body, level=6)
            wire = header + body
            transmitted_params = int(len(shared_indices))

        else:  # self.mode == "ef_topk"
            k = max(1, int(np.ceil(delta.size * self.keep_ratio)))
            if k < delta.size:
                idx = np.argpartition(np.abs(corrected), -k)[-k:]
                idx = np.sort(idx.astype(np.uint32))
            else:
                idx = np.arange(delta.size, dtype=np.uint32)

            sub_vals = corrected[idx]
            q_vals, scale = quantize_symmetric(sub_vals, bits=self.bits)
            deq_sub = dequantize_symmetric(q_vals, scale, bits=self.bits)

            reconstructed = np.zeros_like(delta)
            reconstructed[idx] = deq_sub

            if self.use_error_feedback:
                self.residuals[client_id] = corrected - reconstructed

            # Delta-encode sorted indices for compact serialization
            idx_gaps = np.empty_like(idx, dtype=np.uint32)
            idx_gaps[0] = idx[0]
            if len(idx) > 1:
                idx_gaps[1:] = idx[1:] - idx[:-1]
            # Use uint16 gaps when max gap fits (<65535)
            use_u16 = bool(len(idx_gaps) == 0 or idx_gaps.max() < 65535)
            gap_bytes = idx_gaps.astype(np.uint16).tobytes() if use_u16 else idx_gaps.tobytes()

            # Wire format: mode(1B)=2, bits(1B), u16_flag(1B), k(4B), scale(4B), gap_len(4B) + gaps + q_vals
            raw_body = gap_bytes + q_vals.tobytes()
            comp_body = zlib.compress(raw_body, level=6) if self.use_zlib else raw_body
            header = struct.pack("<BBBIfI", 2, self.bits, int(use_u16), k, float(scale), len(gap_bytes))
            wire = header + comp_body
            transmitted_params = int(k)

        rmse = float(np.sqrt(np.mean((reconstructed - delta) ** 2)))
        metrics = CompressionMetrics(
            mode=self.mode,
            keep_ratio=self.keep_ratio,
            bits=self.bits,
            total_params=delta.size,
            transmitted_params=transmitted_params,
            uncompressed_bytes=uncompressed_bytes,
            compressed_bytes=len(wire),
            reduction_pct=round((1.0 - len(wire) / uncompressed_bytes) * 100.0, 2),
            reconstruction_rmse=round(rmse, 6),
        )
        return wire, reconstructed, metrics

    def decompress(
        self,
        wire: bytes,
        shared_indices: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Server-side exact deserialization of a compressed client payload."""
        mode_id = wire[0]
        if mode_id == 0:
            _, _bits, total_p = struct.unpack("<BBI", wire[:6])
            body = zlib.decompress(wire[6:]) if self.use_zlib else wire[6:]
            return np.frombuffer(body, dtype=np.float32).copy()

        if mode_id == 1:
            _, bits, m, scale = struct.unpack("<BBIf", wire[:10])
            body = zlib.decompress(wire[10:]) if self.use_zlib else wire[10:]
            dtype = np.int8 if bits == 8 else (np.int16 if bits == 16 else np.float32)
            q_vals = np.frombuffer(body, dtype=dtype)
            deq = dequantize_symmetric(q_vals, scale, bits=bits)
            out = np.zeros(self.total_params, dtype=np.float32)
            if shared_indices is None:
                shared_indices = np.arange(m, dtype=np.uint32)
            out[shared_indices] = deq
            return out

        if mode_id == 2:
            _, bits, use_u16, k, scale, gap_len = struct.unpack("<BBBIfI", wire[:15])
            body = zlib.decompress(wire[15:]) if self.use_zlib else wire[15:]
            gap_dtype = np.uint16 if use_u16 else np.uint32
            gaps = np.frombuffer(body[:gap_len], dtype=gap_dtype).astype(np.uint64)
            idx = np.cumsum(gaps).astype(np.uint32)
            val_dtype = np.int8 if bits == 8 else (np.int16 if bits == 16 else np.float32)
            q_vals = np.frombuffer(body[gap_len:], dtype=val_dtype)
            deq = dequantize_symmetric(q_vals, scale, bits=bits)
            out = np.zeros(self.total_params, dtype=np.float32)
            out[idx] = deq
            return out

        raise ValueError(f"Unknown wire mode byte: {mode_id}")
