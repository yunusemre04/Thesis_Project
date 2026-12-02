# EcoSense — Android Mobile Application (SecAda-FedHAR v2)

Native Kotlin + Jetpack Compose (Material Design 3) Android application for privacy-preserving, on-device Human Activity Recognition and ISO 7730 thermal-aware Home Energy Management.

## Highlights

1. **Zero-JNI Exact Kotlin Inference (`HarNet1DKernel`):** Loads the exact `148,376`-byte (`144.90 KiB`) FP32 weight binary (`app/src/main/assets/harnet1d_uci_har_weights.bin`) with bit-exact parity against PyTorch (`0.0` max logit diff), full **Android 15/16 16 KB memory-page compliance**, and zero heavy native `.so` runtime bloat.
2. **Direct Raw 9-Channel 50 Hz IMU Pipeline:** Streams `TYPE_LINEAR_ACCELERATION`, `TYPE_GYROSCOPE`, and `TYPE_ACCELEROMETER` directly into `[1, 9, 128]` tensors with a client-side 27-dimensional temporal similarity filter (`tau = 0.98`) that skips repetitive sedentary windows.
3. **Separated Millisecond Latency Profiling:** Independently measures physical 50 Hz sensor acquisition (`2,560 ms`), temporal filter + z-score normalization (`0.15 ± 0.01 ms`), pure on-device CNN forward pass (**`3.71 ± 0.48 ms`** on Samsung Galaxy M34 / Android 16), and total process PSS memory (`118.1 MB`), plus a 20-run benchmark exporter (`History -> Copy Report`).
4. **Live ISO 7730 Thermal Comfort & HEMS Controls:** Real-time metabolic rate mapping, Summer Cooling / Winter Heating seasonal mode toggle, Comfort Meter (PMV/PPD), live session energy savings, manual setpoint override slider, and contextual `?` help guides.

## Build & Run

1. Open `mobile_app/` in Android Studio.
2. Connect an Android 10–16 device (or emulator) and run the `app` configuration.
3. *(Optional)* Start the FastAPI backend (`uvicorn api_server.main:app --host 0.0.0.0 --port 8000`) and enter your PC's LAN IP in the **System** tab to test Cloud Mode or over-the-air `144.90 KiB` model weight sync.
