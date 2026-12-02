# Human Activity Recognition System

**Resource-Adaptive, Dropout-Resilient Secure Federated Human Activity Recognition for Thermal-Aware Home Energy Management Systems (HEMS)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](#key-innovations)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](api_server/README.md)
[![Android](https://img.shields.io/badge/Android-Kotlin%20%2B%20Compose-3DDC84?logo=android&logoColor=white)](mobile_app/README.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Branch Guide:** The original thesis prototype has been archived intact on the [`v1-legacy`](../../tree/v1-legacy) branch. The `main` branch hosts the rebuilt **v2** end-to-end framework—combining raw 50 Hz inertial Federated Learning, verifiable shared-subspace Secure Aggregation, an RK4 2R2C + ISO 7730 thermal comfort simulator, a unified FastAPI server, and the zero-JNI **EcoSense** Android application.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Edge["EcoSense Android Client (Kotlin + Compose)"]
        S["Raw 9-ch 50 Hz IMU<br/>(128 samples / 2.56 s)"] --> TF["27-dim Temporal Filter<br/>(tau = 0.98, -65.4% pass)"]
        TF --> CNN["Zero-JNI HARNet-1D<br/>(144.9 KiB FP32, 3.71 ms)"]
        CNN --> HEMS["Live ISO 7730 / PMV<br/>Thermostat Controller"]
        CNN -. "Shared-Subspace Delta<br/>+ X25519/Shamir Mask" .-> API
    end

    subgraph Cloud["Unified FastAPI FL & SecAgg Server"]
        API["REST Endpoints (/api/v2/*)"] --> SEC["Pairwise SecAgg<br/>Unmasking (Z_2^32)"]
        SEC --> AGG["Sample-Weighted<br/>Delta Aggregator"]
        AGG --> W["Global HARNet-1D<br/>(.pt / .bin Weights)"]
    end

    W -. "144.9 KiB OTA Weight Sync" .-> CNN
```

---

## Key Innovations

1. **Compact Raw-IMU Backbone (`fl_core/models.py`):**
   `HARNet-1D` is a GroupNorm-stabilized 1D-CNN (`37,094` trainable parameters, `144.90 KiB` FP32, `1.43M` MACs) operating directly on raw 9-channel 50 Hz windows (`[9, 128]`)—eliminating hand-crafted 561-feature preprocessing bottlenecks and BatchNorm non-IID running-statistic drift across households.
2. **Client-Side Temporal Similarity Gating (`fl_core/temporal_filter.py`):**
   A lightweight 27-dimensional cosine-similarity signature (`tau = 0.98`) skips **65.39%** of redundant sedentary CNN forward passes on-device while preserving **98.32%** activity-transition recall (mean lag `0.017` windows) with only `-0.07%` accuracy delta.
3. **SecAgg-Compatible Shared-Subspace Compression & Dropout-Resilient Privacy (`fl_core/compression.py`, `fl_core/secagg.py`):**
   Pairs server-coordinated shared-subspace error-feedback quantization (`q = 0.50`) with X25519 key agreement and `(t, n)`-threshold Shamir secret sharing over `GF(2^521 - 1)` and ring `Z_{2^32}`. Cuts cryptographic uplink traffic by **49.5%** (`145.68 -> 73.23 KB/round`, including `796 B` key/share metadata) with exact aggregate recovery (`<= 3.5e-5` worst-case error) under up to **25%** mid-round client dropouts. Also benchmarks TLS-only unstructured `EF-Top-k` (`13.43 KB/round`, `90.7%` reduction) to expose the exact privacy–bandwidth Pareto frontier.
4. **Physics-Based 2R2C Building Thermal & ISO 7730 HEMS Simulator (`hems_sim/`):**
   Replaces heuristic power step-functions with an RK4-integrated 2R2C residential zone (`80 m^2`, `Δt = 60 s`), inverter heat-pump COP derating, radiant-compensated ISO 7730 / ASHRAE 55 Fanger PMV/PPD setpoint bisection, and direct propagation of empirical HAR test confusion matrices.
5. **Zero-JNI Android 16 App (`mobile_app/` — *EcoSense*):**
   Replaces legacy 4 KB-aligned native `.so` runtimes with an exact pure-Kotlin FP32 `HarNet1DKernel` (`0.0` max logit diff vs. PyTorch), ensuring native **Android 15/16 16 KB memory-page compliance**, minimal APK size, and millisecond-separated on-device profiling.

---

## Verified Experimental Results

### 1. Federated HAR Benchmarks (3 Seeds, Strictly Subject-Disjoint Raw 50 Hz)

| Paradigm | UCI HAR Raw Acc. | MotionSense Raw Acc. | MotionSense `Dir(0.1)` | Uplink / Client / Round |
|---|---:|---:|---:|---:|
| Centralized DL | `91.99 ± 0.56%` | `87.22 ± 1.39%` | — | Raw sensor stream |
| Local-Only | `74.56 ± 0.36%` | `52.12 ± 1.30%` | — | `0 KB` |
| FedAvg (Uncompressed) | `90.25 ± 0.21%` | `81.98 ± 4.70%` | `87.55%` | `128.8 KB` (plaintext) |
| FedProx | `90.67 ± 0.29%` | `84.99 ± 1.49%` | — | `128.8 KB` (plaintext) |
| FedPer | `89.04 ± 1.33%` | `76.84 ± 7.14%` | — | `128.8 KB` (plaintext) |
| **SecAda-FedHAR (Ours)** | **`89.50 ± 0.74%`** (`90.40%` ref) | **`83.24 ± 3.03%`** | **`92.06%`** (`+4.51%`) | **`73.23 KB`** (`-49.5%` w/ SecAgg) |

### 2. 7-Day Physics-Based 2R2C HEMS & ISO 7730 Comfort Evaluation

| Scenario | Controller | Daily HVAC (kWh/d) | Energy Saved | Mean `\|PMV\|` | Steady-State Cat-B Comfort |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Summer Cooling** | Static Schedule (`22.5 °C`) | `11.54` | `0.00%` | `0.631` | `46.8%` (`41.7%` all-day) |
| **Summer Cooling** | **SecAda-FedHAR (Ours)** | **`9.57`** | **`17.10%`** | **`0.361`** | **`88.9%`** (`79.3%` all-day) |
| **Winter Heating** | Static Schedule (`21.5 °C`) | `16.52` | `0.00%` | `0.422` | `86.4%` |
| **Winter Heating** | **SecAda-FedHAR (Ours)** | **`14.95`** | **`9.49%`** | **`0.415`** | **`87.5%`** |

### 3. Physical On-Device Benchmark — *EcoSense* on Samsung Galaxy M34 (`SM-M346B2`, Android 16 / SDK 36, 20 Runs)

| Pipeline Stage | Measured Value | Notes |
|---|---:|---|
| Model Weight Binary (`HARNet-1D`) | `144.90 KiB` | `37,094` FP32 params, zero-JNI Kotlin kernel |
| Physical 50 Hz Window Acquisition | `2,560.0 ms` | Fixed hardware sampling (`128` samples @ `50 Hz`) |
| Temporal Filter + Z-Score Norm. | `0.15 ± 0.01 ms` | 27-dim cosine signature + 9-ch normalization |
| **Pure On-Device CNN Inference** | **`3.71 ± 0.48 ms`** | Min `3.27 ms` / Max `5.07 ms` |
| **Effective Compute (w/ Temporal Gate)** | **`1.44 ms/window`** | `65.39%` sedentary windows bypassed at `0 ms` CNN |
| Total App Process Memory (PSS) | **`118.1 MB`** | Full Compose UI + sensors + `HarNet1DKernel` |

---

## Repository Structure

```text
├── fl_core/
│   ├── models.py               # GroupNorm HARNet-1D + exact parameter/MAC/wire-byte accounting
│   ├── temporal_filter.py      # 27-dim cosine similarity filter & transition-recall evaluator
│   ├── compression.py          # Shared-subspace error-feedback codec & TLS-only EF-Top-k
│   ├── secagg.py               # Pairwise X25519 + (t, n)-Shamir SecAgg over GF(2^521 - 1) & Z_{2^32}
│   ├── partitioning.py         # Subject-disjoint natural & Dirichlet non-IID partitioning + TV/JS metrics
│   ├── runner.py               # Reproducible CLI experiment orchestrator (multi-seed, ablations, dropouts)
│   ├── algorithms/trainers.py  # Centralized, Local-Only, FedAvg, FedProx, FedPer, SecAda-FedHAR
│   └── datasets/               # Raw 9-channel 50 Hz loaders for UCI HAR & MotionSense
├── hems_sim/
│   ├── thermal_model.py        # RK4-integrated 2R2C residential thermal zone + inverter HVAC
│   ├── comfort_pmv.py          # Exact ISO 7730 Fanger PMV/PPD & radiant-compensated setpoint solver
│   └── evaluate_hems.py        # 7-day seasonal evaluation with empirical HAR confusion propagation
├── api_server/                 # Unified FastAPI FL, SecAgg, DL comparison & live HEMS server
├── mobile_app/                 # EcoSense Android app (Kotlin, Jetpack Compose, zero-JNI HarNet1DKernel)
├── notebooks/
│   └── run_all_experiments_colab.ipynb   # One-click Google Colab GPU experiment notebook
├── results/                    # Verified JSON experiment summaries, device benchmark & trained weights
├── tests/                      # 17 automated unit & integration tests (fl_core, hems_sim, api_server)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Install Dependencies & Run Tests
```bash
git clone https://github.com/yunusemre04/Thesis_Project.git
cd Thesis_Project
pip install -r requirements.txt
pytest tests/ -v
```

### 2. Run Full FL & 2R2C HEMS Experiments
You can either run the full GPU suite in Google Colab using [`notebooks/run_all_experiments_colab.ipynb`](notebooks/run_all_experiments_colab.ipynb), or execute locally via CLI:
```bash
# Full multi-seed benchmark on UCI HAR Raw (or --dataset motionsense)
python -m fl_core.runner --dataset uci_har --mode full --output results/

# 7-day seasonal 2R2C thermal comfort & HVAC savings evaluation
python -m hems_sim.evaluate_hems --fl-results results/uci_har_summary.json --output results/hems_results.json
```

### 3. Start the FastAPI Aggregation Server
```bash
uvicorn api_server.main:app --host 0.0.0.0 --port 8000
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`. See [`api_server/README.md`](api_server/README.md) for all 12 endpoints and `curl` examples.

### 4. Build & Deploy **EcoSense** (Android)
Open [`mobile_app/`](mobile_app/) in Android Studio and run on any Android 10–16 device. See [`mobile_app/README.md`](mobile_app/README.md) for architecture details and LAN server pairing.

---

## License

This project is released under the [Apache License 2.0](LICENSE).
