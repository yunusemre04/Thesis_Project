# EcoSense — Android Edge HAR & Smart Comfort App

**EcoSense** is the native Kotlin + Jetpack Compose (Material Design 3) Android client for **SecAda-FedHAR**. It performs 100% private, on-device Human Activity Recognition directly on raw 50 Hz smartphone IMU streams, dynamically regulates a simulated ISO 7730 residential thermostat, and supports over-the-air model weight sync and edge-vs.-cloud latency benchmarking with [`api_server/`](../api_server/README.md).

---

## Key Features

- **Zero-JNI Exact Kotlin Inference (`HarNet1DKernel`):**
  Executes the complete GroupNorm `HARNet-1D` forward pass directly in pure Kotlin over the exact `148,376`-byte (`144.90 KiB`) FP32 binary (`app/src/main/assets/harnet1d_uci_har_weights.bin`) with `0.0` max absolute logit difference against PyTorch. Removing legacy native `.so` runtimes guarantees full **Android 15/16 16 KB memory-page compliance** and a compact APK footprint.
- **Raw 9-Channel 50 Hz IMU Pipeline (`RawImuWindowCollector`):**
  Acquires `TYPE_LINEAR_ACCELERATION`, `TYPE_GYROSCOPE`, and `TYPE_ACCELEROMETER` directly into `[9, 128]` (`2.56 s`) tensors with train-fitted per-channel z-score normalization and a 27-dimensional cosine temporal similarity filter (`tau = 0.98`) to skip repetitive idle windows.
- **Consumer-Friendly Material 3 Interface (`SecAdaApp.kt`):**
  Four dedicated tabs with matched lightweight vector icons (`AppIcons.kt`, ~1 KB total) and contextual **`?`** plain-language help dialogs:
  - **Home:** *Current Activity* (`Live Stream` & `Quick Scan` + collapsible activity probabilities), *Smart Comfort & Energy* (`Summer Cooling` / `Winter Heating`, live ISO 7730 Comfort Meter, session energy saved, manual temperature override), and *Speed & Memory* (separated latency profiler + `20x Speed Test` + private label correction).
  - **Cloud:** Side-by-side server inference (`Cloud Scan` & `20x Cloud Test`) measuring real LAN RTT vs. pure server AI latency.
  - **History:** Local scan & correction log with one-tap JSON benchmark export (`Copy Report`).
  - **System:** Home server connectivity check, one-tap `144.90 KiB` OTA model update, and collapsible on-device AI technical specs.

---

## Verified Physical Device Benchmark

Measured directly via `Home -> 20x Speed Test` (`History -> Copy Report`) on a physical **Samsung Galaxy M34 (`SM-M346B2`, Exynos 1280, Android 16 / SDK 36)** (archived in [`results/mobile_device_benchmark.json`](../results/mobile_device_benchmark.json)):

| Metric | Measured Value | Details |
|---|---:|---|
| Model Binary (`harnet1d_uci_har_weights.bin`) | `144.90 KiB` | `37,094` FP32 parameters, zero-JNI Kotlin |
| Physical 50 Hz Window Acquisition | `2,560.0 ms` | Fixed hardware sampling (`128` samples @ `50 Hz`) |
| 27-dim Filter + Z-Score Normalization | `0.15 ± 0.01 ms` | Per-window pre-processing |
| **Pure On-Device CNN Inference** | **`3.71 ± 0.48 ms`** | Min `3.27 ms` / Max `5.07 ms` across 20 runs |
| **Effective Compute (w/ Temporal Gate)** | **`1.44 ms/window`** | `65.39%` sedentary windows bypassed at `0 ms` |
| Mean App Process Memory (PSS) | **`118.1 MB`** | Compose UI + IMU listeners + `HarNet1DKernel` |

---

## Source Layout

```text
mobile_app/app/src/main/
├── AndroidManifest.xml
├── assets/
│   ├── harnet1d_uci_har_weights.bin     # Exact 148,376-byte FP32 weights
│   └── harnet1d_uci_har_norm.json       # Per-channel z-score mean/std & class names
├── java/com/hems/secadafedhar/
│   ├── MainActivity.kt                  # Entry activity + AndroidViewModelFactory
│   ├── sensor/RawImuWindowCollector.kt  # 50 Hz 9-channel IMU acquisition
│   ├── ml/EdgeHarInferenceEngine.kt     # Zero-JNI HarNet1DKernel + temporal filter + profiler
│   ├── hems/LocalComfortController.kt   # Live 2R2C + ISO 7730 PMV/PPD controller
│   ├── network/HemsApiClient.kt         # REST client for FastAPI server & OTA weight sync
│   ├── data/HistoryStore.kt             # Local run history & JSON benchmark exporter
│   ├── viewmodel/MainViewModel.kt       # MVVM StateFlow state & 20x benchmark runner
│   └── ui/
│       ├── SecAdaApp.kt                 # 4-tab Material 3 Compose UI
│       ├── components/AppIcons.kt       # Lightweight custom vector icons & "?" help badge
│       └── theme/SecAdaTheme.kt         # Emerald-teal & sapphire Material 3 light/dark theme
└── res/                                 # Adaptive & WebP launcher icons, strings, themes
```

---

## Build & Run

1. Open `mobile_app/` in **Android Studio** (AGP 8.x / Kotlin 2.x, `compileSdk = 35`, `minSdk = 26`).
2. Connect an Android 10–16 device with USB debugging enabled and click **Run (`app`)**.
3. *(Optional — Cloud Comparison & OTA Weight Sync):*
   - Start the FastAPI backend on your PC (`uvicorn api_server.main:app --host 0.0.0.0 --port 8000`).
   - Ensure your phone and PC are on the same Wi-Fi network (and Windows Firewall allows TCP port `8000`).
   - Open the **System** tab in **EcoSense**, enter `http://<YOUR_PC_LAN_IP>:8000`, and tap **Test Connection** or **Update AI**.
