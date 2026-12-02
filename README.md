# SecAda-FedHAR & EcoSense

**Resource-Adaptive, Dropout-Resilient Secure Federated Human Activity Recognition for Thermal-Aware Home Energy Management Systems (HEMS).**

> **Branch Note:** The original thesis prototype has been archived on the [`v1-legacy`](../../tree/v1-legacy) branch. The `main` branch hosts the rebuilt v2 end-to-end PyTorch, FastAPI, 2R2C thermal simulator, and zero-JNI Android (**EcoSense**) implementation.

## Key Capabilities

- **Compact Raw-IMU Backbone (`fl_core/`):** GroupNorm-stabilized 1D-CNN (`HARNet-1D`, `37,094` trainable parameters, `144.90 KiB` FP32, `1.43M` MACs) operating directly on raw 9-channel 50 Hz inertial windows (`[9, 128]`, 2.56 s) across strictly subject-disjoint **UCI HAR Raw** and **MotionSense Raw** splits.
- **Temporal Similarity Gating (`fl_core/temporal_filter.py`):** 27-dimensional cosine-similarity filter (`tau = 0.98`) pruning **65.39%** of redundant sedentary on-device CNN forward passes at **98.32%** activity-transition recall (`-0.07%` accuracy delta).
- **SecAgg-Compatible Compression & Pairwise Privacy (`fl_core/compression.py`, `fl_core/secagg.py`):** Server-coordinated shared-subspace error-feedback quantization paired with X25519 key agreement and `(t, n)`-threshold Shamir secret sharing over `GF(2^521 - 1)` and ring `Z_{2^32}`—cutting cryptographic uplink traffic by **49.5%** (`145.68 -> 73.23 KB/round`) with exact aggregate recovery (`<= 3.5e-5` error) under up to **25%** mid-round client dropouts.
- **Physics-Based 2R2C Building Thermal & ISO 7730 HEMS Simulator (`hems_sim/`):** RK4-integrated 2R2C residential zone (`80 m^2`) coupled with radiant-compensated ISO 7730 / ASHRAE 55 Fanger PMV/PPD comfort control and empirical HAR confusion-matrix error propagation (**17.10%** summer cooling and **9.49%** winter heating HVAC savings; **88.9%** steady-state Category-B comfort compliance).
- **Unified FastAPI Aggregation Server (`api_server/`):** Sample-weighted PyTorch FL aggregator, compressed delta endpoints, X25519/Shamir SecAgg round coordinator, centralized DL comparison endpoint, and compact FP32 weight distribution (`/api/v2/model/download-lite`).
- **EcoSense Android App (`mobile_app/`):** Native Kotlin + Jetpack Compose (Material 3) app executing an exact zero-JNI FP32 `HarNet1DKernel` (Android 16 / 16 KB memory-page compliant, **3.71 ± 0.48 ms** pure inference and **118.1 MB** PSS memory on Samsung Galaxy M34).

## Repository Structure

```text
├── fl_core/          # HARNet-1D, raw UCI HAR & MotionSense loaders, FL trainers, compression, SecAgg
├── hems_sim/         # 2R2C thermal zone, ISO 7730 PMV/PPD comfort solver, 7-day seasonal evaluation
├── api_server/       # Unified FastAPI FL + SecAgg + HEMS backend
├── mobile_app/       # EcoSense Android app (Kotlin, Jetpack Compose, zero-JNI HarNet1DKernel)
├── notebooks/        # End-to-end Google Colab GPU experiment runner
├── results/          # Verified JSON summaries and compact trained HARNet-1D weight artifacts
├── tests/            # Automated unit & integration tests (fl_core, hems_sim, api_server)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Python Environment & Verification Tests
```bash
pip install -r requirements.txt
pytest tests/ -v
```

### 2. Run Federated Learning & 2R2C HEMS Benchmarks
```bash
# Run full benchmark suite on UCI HAR Raw or MotionSense Raw (or use notebooks/run_all_experiments_colab.ipynb)
python -m fl_core.runner --dataset uci_har --mode full --output results/
python -m hems_sim.evaluate_hems --fl-results results/uci_har_summary.json --output results/hems_results.json
```

### 3. Start the FastAPI Aggregation Server
```bash
uvicorn api_server.main:app --host 0.0.0.0 --port 8000
```

### 4. Build & Deploy **EcoSense** (Android)
Open `mobile_app/` in Android Studio (Arctic Fox / Ladybug or newer) and deploy directly to any Android 10–16 device. See [`mobile_app/README.md`](mobile_app/README.md) for details.

## License

Licensed under the [Apache License 2.0](LICENSE).
