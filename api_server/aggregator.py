"""
Unified PyTorch Model Manager, Sample-Weighted FL Aggregator, and Live 2R2C HEMS Controller.
"""

from __future__ import annotations

import base64
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from api_server.secagg_coordinator import SecAggRoundSession
from fl_core.compression import (
    AdaptiveUpdateCompressor,
    flatten_state_dict,
    generate_shared_subspace_indices,
    unflatten_to_state_dict,
)
from fl_core.datasets.uci_har import UCI_HAR_LABELS
from fl_core.models import HARNet1D, summarize_model
from hems_sim.comfort_pmv import (
    ACTIVITY_METABOLIC_RATES,
    compute_pmv_ppd,
    metabolic_heat_watts,
    solve_comfort_setpoint,
)
from hems_sim.thermal_model import BuildingThermalParams, ThermalZone2R2C


class FederatedHEMSManager:
    """Holds global HARNet1D model, multi-client aggregation buffer, SecAgg session, and live 2R2C HEMS."""

    def __init__(
        self,
        model_dir: Path,
        min_clients: int = 2,
        keep_ratio: float = 0.50,
        quant_bits: int = 16,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.min_clients = max(2, int(min_clients))
        self.keep_ratio = float(keep_ratio)
        self.quant_bits = int(quant_bits)

        self.model = HARNet1D(in_channels=9, num_classes=len(UCI_HAR_LABELS)).eval()
        self.class_names = list(UCI_HAR_LABELS)
        self.channel_mean = np.zeros((1, 9, 1), dtype=np.float32)
        self.channel_std = np.ones((1, 9, 1), dtype=np.float32)

        self.round_id = 1
        flat, self.flat_meta = flatten_state_dict(self.model.state_dict())
        self.total_params = int(flat.size)
        self.compressor = AdaptiveUpdateCompressor(
            total_params=self.total_params,
            mode="shared_subspace",
            keep_ratio=self.keep_ratio,
            bits=self.quant_bits,
            use_error_feedback=False,
            use_zlib=True,
        )

        # Plaintext compressed buffer (when TLS-only mode is used)
        self.delta_buffer: List[np.ndarray] = []
        self.sample_buffer: List[int] = []
        self.client_ids_buffer: List[str] = []

        # SecAgg round session
        self.secagg_session = self._new_secagg_session()

        # Live 2R2C HEMS thermal controller (for dynamic mobile dashboard telemetry)
        self.thermal_zone = ThermalZone2R2C(BuildingThermalParams(), t_in_init=24.2, t_env_init=24.5, dt_sec=60.0)
        self.static_zone = ThermalZone2R2C(BuildingThermalParams(), t_in_init=24.2, t_env_init=24.5, dt_sec=60.0)
        self.cum_adaptive_kwh = 0.0
        self.cum_static_kwh = 0.0
        self.telemetry_steps = 0

        self._try_load_pretrained()
        self.export_torchscript()

    def _active_subspace(self) -> np.ndarray:
        return generate_shared_subspace_indices(
            total_params=self.total_params,
            keep_ratio=self.keep_ratio,
            round_idx=self.round_id,
            seed=42,
        )

    def _new_secagg_session(self) -> SecAggRoundSession:
        idx = self._active_subspace()
        return SecAggRoundSession(
            round_id=self.round_id,
            vector_dim=int(len(idx)),
            min_clients=self.min_clients,
        )

    def _try_load_pretrained(self) -> None:
        pt_path = self.model_dir / "harnet1d_uci_har.pt"
        norm_path = self.model_dir / "harnet1d_uci_har_norm.json"
        if pt_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    loaded = torch.jit.load(str(pt_path), map_location="cpu")
                self.model.load_state_dict(loaded.state_dict(), strict=False)
            except Exception:
                pass
        if norm_path.exists():
            info = json.loads(norm_path.read_text(encoding="utf-8"))
            self.channel_mean = np.array(info["channel_mean"], dtype=np.float32).reshape(1, 9, 1)
            self.channel_std = np.array(info["channel_std"], dtype=np.float32).reshape(1, 9, 1)

    def export_torchscript(self) -> Path:
        out_path = self.model_dir / "live_harnet1d.pt"
        lite_path = self.model_dir / "live_harnet1d.ptl"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = torch.jit.trace(self.model.eval(), torch.randn(1, 9, 128))
            traced.save(str(out_path))
            try:
                traced._save_for_lite_interpreter(str(lite_path))
            except Exception:
                pass
        return out_path

    def export_mobile_lite(self) -> Path:
        """Export exact 148,376-byte little-endian FP32 weight binary for 16KB-safe Android runtime."""
        out_path = self.model_dir / "live_harnet1d_weights.bin"
        keys = [
            "body.0.weight", "body.1.weight", "body.1.bias",
            "body.4.weight", "body.5.weight", "body.5.bias",
            "body.8.weight", "body.9.weight", "body.9.bias",
            "head.1.weight", "head.1.bias", "head.4.weight", "head.4.bias",
        ]
        sd = self.model.state_dict()
        flat = np.concatenate([sd[k].detach().cpu().numpy().astype("<f4").ravel() for k in keys])
        out_path.write_bytes(flat.tobytes())
        return out_path

    def get_model_info(self) -> Dict:
        summary = summarize_model(self.model)
        subspace = self._active_subspace()
        return {
            "round_id": self.round_id,
            "min_clients_k_min": self.min_clients,
            "compression": {
                "mode": "shared_subspace",
                "keep_ratio": self.keep_ratio,
                "quant_bits": self.quant_bits,
                "subspace_dim": int(len(subspace)),
            },
            "pending_plain_updates": len(self.delta_buffer),
            "secagg_registered_clients": len(self.secagg_session.pub_keys),
            "class_names": self.class_names,
            "channel_mean": self.channel_mean.squeeze().tolist(),
            "channel_std": self.channel_std.squeeze().tolist(),
            "model_summary": summary.to_dict(),
        }

    @torch.no_grad()
    def predict_raw_window(self, window_9x128: List[List[float]]) -> Dict:
        t0 = time.perf_counter()
        arr = np.asarray(window_9x128, dtype=np.float32)
        if arr.shape != (9, 128):
            raise ValueError(f"Expected raw IMU window shape (9, 128), got {arr.shape}.")
        normed = (arr[None, :, :] - self.channel_mean) / np.maximum(self.channel_std, 1e-8)
        logits = self.model(torch.from_numpy(normed))
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        pred_idx = int(np.argmax(probs))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "activity": self.class_names[pred_idx],
            "class_index": pred_idx,
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {c: round(float(probs[i]), 4) for i, c in enumerate(self.class_names)},
            "server_inference_ms": round(infer_ms, 3),
        }

    def submit_compressed_delta(self, client_id: str, payload_b64: str, num_samples: int) -> Dict:
        """Accept compressed shared-subspace delta; aggregate once K_min barrier is met."""
        wire = base64.b64decode(payload_b64)
        subspace = self._active_subspace()
        delta = self.compressor.decompress(wire, shared_indices=subspace)

        self.delta_buffer.append(delta)
        self.sample_buffer.append(int(num_samples))
        self.client_ids_buffer.append(client_id)

        if len(self.delta_buffer) < self.min_clients:
            return {
                "aggregated": False,
                "round_id": self.round_id,
                "received_bytes": len(wire),
                "buffer_count": len(self.delta_buffer),
                "k_min": self.min_clients,
            }

        t0 = time.perf_counter()
        total_n = sum(self.sample_buffer)
        agg_delta = np.zeros(self.total_params, dtype=np.float32)
        for d, n_k in zip(self.delta_buffer, self.sample_buffer):
            agg_delta += (n_k / max(1.0, float(total_n))) * d

        self._apply_global_delta(agg_delta)
        agg_ms = (time.perf_counter() - t0) * 1000.0
        completed_round = self.round_id
        clients_used = list(self.client_ids_buffer)

        self.delta_buffer.clear()
        self.sample_buffer.clear()
        self.client_ids_buffer.clear()
        self.round_id += 1
        self.secagg_session = self._new_secagg_session()

        return {
            "aggregated": True,
            "completed_round": completed_round,
            "next_round_id": self.round_id,
            "clients_aggregated": clients_used,
            "total_samples": total_n,
            "received_bytes": len(wire),
            "aggregation_ms": round(agg_ms, 3),
        }

    def finalize_secagg_round(self) -> Dict:
        """Unmask and apply SecAgg aggregated subspace delta to global HARNet1D."""
        avg_sub, total_n, unmask_ms = self.secagg_session.finalize_unmask()
        subspace = self._active_subspace()
        full_delta = np.zeros(self.total_params, dtype=np.float32)
        full_delta[subspace] = avg_sub
        self._apply_global_delta(full_delta)

        completed_round = self.round_id
        self.round_id += 1
        self.secagg_session = self._new_secagg_session()
        return {
            "aggregated": True,
            "completed_round": completed_round,
            "next_round_id": self.round_id,
            "total_samples": total_n,
            "unmask_ms": round(unmask_ms, 3),
        }

    def _apply_global_delta(self, agg_delta: np.ndarray) -> None:
        sd = self.model.state_dict()
        flat, _ = flatten_state_dict(sd)
        updated = unflatten_to_state_dict(flat + agg_delta, self.flat_meta, sd)
        self.model.load_state_dict(updated)
        self.export_torchscript()

    def update_live_hems_telemetry(
        self,
        activity: str,
        t_out_c: float = 32.0,
        rh_pct: float = 50.0,
        season: str = "cooling",
        manual_override_setpoint: Optional[float] = None,
    ) -> Dict:
        """Step the live 2R2C thermal zone and return real dynamic comfort & savings telemetry."""
        act = activity.upper()
        met = ACTIVITY_METABOLIC_RATES.get(act, 1.10)
        clo = 0.50 if season == "cooling" else 1.00
        target_pmv = 0.30 if season == "cooling" else -0.30

        t_set = (
            float(manual_override_setpoint)
            if manual_override_setpoint is not None
            else solve_comfort_setpoint(met=met, clo=clo, rh=rh_pct, target_pmv=target_pmv)
        )
        t_set_static = 22.5 if season == "cooling" else 22.0
        q_met = metabolic_heat_watts(act)
        q_sol = 450.0 if season == "cooling" else 150.0

        st_ada = self.thermal_zone.step(t_out=t_out_c, t_set=t_set, q_met_w=q_met, q_sol_w=q_sol, mode=season)
        st_stat = self.static_zone.step(t_out=t_out_c, t_set=t_set_static, q_met_w=q_met, q_sol_w=q_sol, mode=season)

        pmv, ppd = compute_pmv_ppd(st_ada["t_in"], st_ada["t_rad"], rh=rh_pct, met=met, clo=clo)

        self.cum_adaptive_kwh += st_ada["p_hvac_kw"] / 60.0
        self.cum_static_kwh += st_stat["p_hvac_kw"] / 60.0
        self.telemetry_steps += 1
        savings_pct = (
            ((self.cum_static_kwh - self.cum_adaptive_kwh) / self.cum_static_kwh) * 100.0
            if self.cum_static_kwh > 1e-6
            else 0.0
        )

        return {
            "activity": act,
            "metabolic_rate_met": round(met, 2),
            "metabolic_heat_w": round(q_met, 1),
            "optimal_setpoint_c": round(t_set, 2),
            "indoor_temp_c": round(st_ada["t_in"], 2),
            "pmv": round(pmv, 3),
            "ppd_pct": round(ppd, 2),
            "hvac_power_kw": round(st_ada["p_hvac_kw"], 3),
            "static_baseline_power_kw": round(st_stat["p_hvac_kw"], 3),
            "session_savings_kwh": round(self.cum_static_kwh - self.cum_adaptive_kwh, 4),
            "session_savings_pct": round(savings_pct, 2),
            "telemetry_minutes": self.telemetry_steps,
        }
