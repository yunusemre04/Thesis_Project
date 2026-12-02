"""
FastAPI REST Server for SecAda-FedHAR (v2).

Run locally:
  uvicorn api_server.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api_server.aggregator import FederatedHEMSManager

app = FastAPI(
    title="SecAda-FedHAR HEMS API (v2)",
    version="2.0.0",
    description="Unified PyTorch FL Aggregator with Shared-Subspace Compression, Pairwise SecAgg, and 2R2C Thermal HEMS.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REPO_ROOT = Path(__file__).resolve().parents[1]
manager = FederatedHEMSManager(
    model_dir=REPO_ROOT / "results" / "models",
    min_clients=2,
    keep_ratio=0.50,
    quant_bits=16,
)


class RawImuPredictRequest(BaseModel):
    window: List[List[float]] = Field(..., description="Raw 9x128 50Hz IMU tensor")


class CompressedUpdateRequest(BaseModel):
    client_id: str
    payload_b64: str
    num_samples: int = Field(..., ge=1)


class SecAggRegisterRequest(BaseModel):
    client_id: str
    pubkey_b64: str


class SecAggMaskedRequest(BaseModel):
    client_id: str
    masked_ring_b64: str
    num_samples: int = Field(..., ge=1)


class SecAggUnmaskRequest(BaseModel):
    b_shares: Dict[str, Tuple[int, int]] = Field(default_factory=dict)
    sk_shares: Dict[str, Tuple[int, int]] = Field(default_factory=dict)


class HemsTelemetryRequest(BaseModel):
    activity: str
    t_out_c: float = 32.0
    rh_pct: float = 50.0
    season: str = "cooling"
    manual_override_setpoint: Optional[float] = None


@app.get("/health")
def health() -> Dict:
    return {"status": "ok", "round_id": manager.round_id}


@app.get("/api/v2/model/info")
def model_info() -> Dict:
    return manager.get_model_info()


@app.get("/api/v2/model/download")
def download_model() -> FileResponse:
    path = manager.export_torchscript()
    return FileResponse(path=str(path), filename="live_harnet1d.pt", media_type="application/octet-stream")


@app.get("/api/v2/model/download-lite")
def download_mobile_lite_model() -> FileResponse:
    path = manager.export_mobile_lite()
    return FileResponse(path=str(path), filename="live_harnet1d_weights.bin", media_type="application/octet-stream")


@app.get("/api/v2/model/norm")
def model_normalization() -> Dict:
    return {
        "class_names": manager.class_names,
        "channel_mean": manager.channel_mean.squeeze().tolist(),
        "channel_std": manager.channel_std.squeeze().tolist(),
        "round_id": manager.round_id,
    }


@app.post("/api/v2/dl/predict")
def dl_predict(req: RawImuPredictRequest) -> Dict:
    try:
        return manager.predict_raw_window(req.window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v2/fl/submit_compressed")
def fl_submit_compressed(req: CompressedUpdateRequest) -> Dict:
    try:
        return manager.submit_compressed_delta(req.client_id, req.payload_b64, req.num_samples)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v2/fl/secagg/register")
def secagg_register(req: SecAggRegisterRequest) -> Dict:
    try:
        return manager.secagg_session.register_client(req.client_id, req.pubkey_b64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v2/fl/secagg/submit")
def secagg_submit(req: SecAggMaskedRequest) -> Dict:
    try:
        return manager.secagg_session.submit_masked_update(req.client_id, req.masked_ring_b64, req.num_samples)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v2/fl/secagg/unmask")
def secagg_unmask(req: SecAggUnmaskRequest) -> Dict:
    manager.secagg_session.submit_unmask_shares(req.b_shares, req.sk_shares)
    return {"status": "shares_accepted"}


@app.post("/api/v2/fl/secagg/finalize")
def secagg_finalize() -> Dict:
    try:
        return manager.finalize_secagg_round()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/v2/hems/telemetry")
def hems_telemetry(req: HemsTelemetryRequest) -> Dict:
    return manager.update_live_hems_telemetry(
        activity=req.activity,
        t_out_c=req.t_out_c,
        rh_pct=req.rh_pct,
        season=req.season,
        manual_override_setpoint=req.manual_override_setpoint,
    )
