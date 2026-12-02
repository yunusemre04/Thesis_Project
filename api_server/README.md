# SecAda-FedHAR FastAPI Server (`api_server/`)

Unified PyTorch Federated Learning & Live 2R2C Thermal HEMS REST server.

## Implemented Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Server health & active federated round ID |
| `GET` | `/api/v2/model/info` | Exact `HARNet-1D` layer summary, active round, subspace `keep_ratio`, and normalization stats |
| `GET` | `/api/v2/model/download` | Download latest TorchScript `.pt` global model |
| `GET` | `/api/v2/model/download-lite` | Download latest PyTorch Mobile Lite `.ptl` model for Android |
| `GET` | `/api/v2/model/norm` | Fetch train-fitted per-channel z-score mean/std and class labels |
| `POST` | `/api/v2/dl/predict` | Server-side centralized inference on raw `[9, 128]` 50 Hz IMU window with isolated `server_inference_ms` |
| `POST` | `/api/v2/fl/submit_compressed` | Submit shared-subspace compressed weight delta (`K_min >= 2` sample-weighted FedAvg barrier) |
| `POST` | `/api/v2/fl/secagg/register` | Register client X25519 ephemeral public key for round `t` |
| `POST` | `/api/v2/fl/secagg/submit` | Submit masked fixed-point ring vector (`Z_{2^32}`) + sample count `n_k` |
| `POST` | `/api/v2/fl/secagg/unmask` | Submit threshold Shamir shares (`b_u` for survivors, `sk_d` for dropped clients) |
| `POST` | `/api/v2/fl/secagg/finalize` | Reconstruct exact masked sum, update global `HARNet-1D`, re-export `.pt` & `.ptl` |
| `POST` | `/api/v2/hems/telemetry` | Step live 2R2C thermal zone & ISO 7730 PMV/PPD controller from live HAR state |

## Running Locally (Windows Anaconda)

```powershell
cd HEMS_FL_v2
$env:KMP_DUPLICATE_LIB_OK="TRUE"
D:\anaconda\python.exe -m uvicorn api_server.main:app --host 0.0.0.0 --port 8000
```

Interactive Swagger docs will be available at `http://localhost:8000/docs`.
