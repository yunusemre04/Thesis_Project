# SecAda-FedHAR FastAPI Server (`api_server/`)

Unified PyTorch Federated Learning aggregator, dropout-resilient **X25519 + Shamir SecAgg** round coordinator, centralized DL comparison backend, compact FP32 weight server, and live **2R2C + ISO 7730 HEMS** telemetry service.

---

## API Endpoints

Interactive OpenAPI / Swagger documentation is served automatically at **`/docs`** (and ReDoc at **`/redoc`**).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server liveness status, active round ID, and device info |
| `GET` | `/api/v2/model/info` | Exact `HARNet-1D` parameter/byte summary, round ID, `K_min` barrier, and compression config |
| `GET` | `/api/v2/model/download` | Download latest global TorchScript model (`.pt`) |
| `GET` | `/api/v2/model/download-lite` | Download exact `148,376`-byte (`144.90 KiB`) little-endian FP32 weight binary for **EcoSense** (`HarNet1DKernel`) |
| `GET` | `/api/v2/model/norm` | Fetch train-fitted per-channel z-score `mean`/`std` arrays and ordered class labels |
| `POST` | `/api/v2/dl/predict` | Centralized server-side inference on a raw `[9, 128]` 50 Hz IMU window with isolated `server_inference_ms` |
| `POST` | `/api/v2/fl/submit_compressed` | Submit a shared-subspace compressed weight delta (`K_min >= 2` sample-weighted FedAvg barrier) |
| `POST` | `/api/v2/fl/secagg/register` | Register a client's ephemeral X25519 public key for round `t` |
| `POST` | `/api/v2/fl/secagg/submit` | Submit a pairwise-masked fixed-point ring vector (`Z_{2^32}`) and sample count `n_k` |
| `POST` | `/api/v2/fl/secagg/unmask` | Submit threshold Shamir shares (`b_u` for surviving clients, `sk_d` for dropped clients) |
| `POST` | `/api/v2/fl/secagg/finalize` | Reconstruct the exact aggregate, update global `HARNet-1D`, and re-export `.pt`, `.ptl`, and `.bin` |
| `POST` | `/api/v2/hems/telemetry` | Step the live 2R2C thermal zone & ISO 7730 PMV/PPD controller from a recognized activity |

---

## Running Locally

### Linux / macOS
```bash
pip install -r requirements.txt
uvicorn api_server.main:app --host 0.0.0.0 --port 8000
```

### Windows (PowerShell)
```powershell
# Optional if using Anaconda PyTorch on Windows to avoid OpenMP duplicate-library errors:
$env:KMP_DUPLICATE_LIB_OK="TRUE"
uvicorn api_server.main:app --host 0.0.0.0 --port 8000
```

---

## Quick Verification (`curl`)

```bash
# 1. Health & active round
curl http://localhost:8000/health

# 2. Model architecture & compression metadata
curl http://localhost:8000/api/v2/model/info

# 3. Download exact 148,376-byte FP32 mobile weights
curl -o harnet1d_weights.bin http://localhost:8000/api/v2/model/download-lite

# 4. Step live 2R2C thermal HEMS controller
curl -X POST http://localhost:8000/api/v2/hems/telemetry \
  -H "Content-Type: application/json" \
  -d '{"activity": "SITTING", "season": "cooling"}'
```

---

## Connecting the **EcoSense** Android App Over LAN

1. Start the server with `--host 0.0.0.0 --port 8000`.
2. Find your machine's LAN IP (`ipconfig` on Windows or `ifconfig`/`ip a` on Linux/macOS) and allow inbound TCP port `8000` in your local firewall.
3. Open **EcoSense → System**, enter `http://<YOUR_LAN_IP>:8000`, and tap **Test Connection**.
