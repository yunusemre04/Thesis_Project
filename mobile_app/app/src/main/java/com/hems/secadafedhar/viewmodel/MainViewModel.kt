package com.hems.secadafedhar.viewmodel

import android.app.Application
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.gson.GsonBuilder
import com.hems.secadafedhar.data.HistoryStore
import com.hems.secadafedhar.data.RunHistoryRecord
import com.hems.secadafedhar.hems.LiveHemsState
import com.hems.secadafedhar.hems.LocalComfortController
import com.hems.secadafedhar.ml.EdgeBenchmarkSummary
import com.hems.secadafedhar.ml.EdgeHarInferenceEngine
import com.hems.secadafedhar.ml.EdgeInferenceOutput
import com.hems.secadafedhar.network.HemsApiClient
import com.hems.secadafedhar.network.RemotePredictRequest
import com.hems.secadafedhar.network.ServerModelInfoResponse
import com.hems.secadafedhar.sensor.RawImuWindow
import com.hems.secadafedhar.sensor.RawImuWindowCollector
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlin.math.sqrt

data class CloudPredictionResult(
    val activity: String,
    val confidencePct: Double,
    val probabilities: Map<String, Double>,
    val windowCaptureMs: Double,
    val networkRttMs: Double,
    val serverInferenceMs: Double,
    val appPssMemoryMb: Double
)

data class CloudBenchmarkSummary(
    val runs: Int,
    val meanNetworkRttMs: Double,
    val stdNetworkRttMs: Double,
    val meanServerInferMs: Double,
    val stdServerInferMs: Double,
    val meanPssMemoryMb: Double
)

data class MainUiState(
    val isModelReady: Boolean = false,
    val modelFileKb: Double = 0.0,
    val isStreamingEdge: Boolean = false,
    val isBusy: Boolean = false,
    val statusMessage: String = "Initializing HARNet-1D...",
    val edgeOutput: EdgeInferenceOutput? = null,
    val hemsState: LiveHemsState? = null,
    val season: String = "cooling",
    val manualOverrideEnabled: Boolean = false,
    val manualSetpointC: Float = 24.0f,
    val edgeBenchmark: EdgeBenchmarkSummary? = null,
    val cloudResult: CloudPredictionResult? = null,
    val cloudBenchmark: CloudBenchmarkSummary? = null,
    val history: List<RunHistoryRecord> = emptyList(),
    val serverUrl: String = HistoryStore.DEFAULT_SERVER_URL,
    val serverOnline: Boolean? = null,
    val serverInfo: ServerModelInfoResponse? = null,
    val classNames: List<String> = listOf(
        "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"
    )
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val collector = RawImuWindowCollector(application)
    private val engine = EdgeHarInferenceEngine(application)
    private val store = HistoryStore(application)
    private var comfortController = LocalComfortController(season = store.getSeason())

    private val _ui = MutableStateFlow(
        MainUiState(
            season = store.getSeason(),
            serverUrl = store.getServerUrl(),
            history = store.loadHistory()
        )
    )
    val ui: StateFlow<MainUiState> = _ui.asStateFlow()

    private var streamJob: Job? = null
    private var lastRawWindow: RawImuWindow? = null

    init {
        viewModelScope.launch {
            val ok = engine.initialize()
            _ui.update {
                it.copy(
                    isModelReady = ok,
                    modelFileKb = engine.getModelFileSizeKb(),
                    classNames = engine.getClassNames(),
                    statusMessage = if (ok) "HARNet-1D Lite ready on-device" else "Failed to load .ptl model"
                )
            }
        }
    }

    fun toggleEdgeStream() {
        if (_ui.value.isStreamingEdge) {
            stopEdgeStream()
            return
        }
        if (!_ui.value.isModelReady) return
        _ui.update { it.copy(isStreamingEdge = true, statusMessage = "Streaming 50 Hz 9-ch IMU...") }
        streamJob = viewModelScope.launch {
            collector.streamWindows().collect { win ->
                lastRawWindow = win
                val out = engine.inferWindow(win, bypassTemporalFilter = false) ?: return@collect
                val overrideVal = if (_ui.value.manualOverrideEnabled) _ui.value.manualSetpointC.toDouble() else null
                val hems = comfortController.updateFromPrediction(
                    activity = out.activity,
                    dtSeconds = 1.28,
                    manualOverrideSetpointC = overrideVal
                )
                _ui.update {
                    it.copy(
                        edgeOutput = out,
                        hemsState = hems,
                        statusMessage = if (out.profile.skippedByTemporalFilter)
                            "Redundant frame gated (0 ms CNN)" else "Live inference active"
                    )
                }
            }
        }
    }

    fun stopEdgeStream() {
        streamJob?.cancel()
        streamJob = null
        _ui.update { it.copy(isStreamingEdge = false, statusMessage = "Stream paused") }
    }

    fun runSingleEdgePrediction() {
        if (_ui.value.isBusy || !_ui.value.isModelReady) return
        stopEdgeStream()
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Capturing 2.56s 50 Hz IMU window...") }
            try {
                val win = collector.streamWindows().first()
                lastRawWindow = win
                val out = engine.inferWindow(win, bypassTemporalFilter = true)
                if (out != null) {
                    val overrideVal = if (_ui.value.manualOverrideEnabled) _ui.value.manualSetpointC.toDouble() else null
                    val hems = comfortController.updateFromPrediction(out.activity, 2.56, overrideVal)
                    val rec = RunHistoryRecord(
                        id = System.currentTimeMillis(),
                        timestampMs = System.currentTimeMillis(),
                        mode = "EDGE_FL",
                        activity = out.activity,
                        confidencePct = out.confidence * 100.0,
                        windowCaptureMs = out.profile.windowCaptureMs,
                        pureComputeMs = out.profile.pureModelInferenceMs,
                        networkRttMs = 0.0,
                        pssMemoryMb = out.profile.nativePssMemoryMb,
                        setpointC = hems.effectiveSetpointC,
                        pmv = hems.pmv
                    )
                    val hist = store.appendRecord(rec)
                    _ui.update {
                        it.copy(
                            isBusy = false,
                            edgeOutput = out,
                            hemsState = hems,
                            history = hist,
                            statusMessage = "On-device prediction complete"
                        )
                    }
                } else {
                    _ui.update { it.copy(isBusy = false, statusMessage = "Inference returned null") }
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, statusMessage = "Error: ${e.message}") }
            }
        }
    }

    fun recordUserFeedback(correctedActivity: String) {
        val current = _ui.value.edgeOutput ?: return
        val hems = _ui.value.hemsState
        val rec = RunHistoryRecord(
            id = System.currentTimeMillis(),
            timestampMs = System.currentTimeMillis(),
            mode = "EDGE_FL",
            activity = current.activity,
            confidencePct = current.confidence * 100.0,
            windowCaptureMs = current.profile.windowCaptureMs,
            pureComputeMs = current.profile.pureModelInferenceMs,
            networkRttMs = 0.0,
            pssMemoryMb = current.profile.nativePssMemoryMb,
            setpointC = hems?.effectiveSetpointC,
            pmv = hems?.pmv,
            userCorrectedLabel = correctedActivity
        )
        val hist = store.appendRecord(rec)
        _ui.update {
            it.copy(
                history = hist,
                statusMessage = "Saved private local label: $correctedActivity (raw data never uploaded)"
            )
        }
    }

    fun runEdge20xBenchmark() {
        if (_ui.value.isBusy || !_ui.value.isModelReady) return
        stopEdgeStream()
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Running 20x pure HARNet-1D benchmark...") }
            try {
                val sample = lastRawWindow?.tensor9x128 ?: collector.streamWindows().first().also { lastRawWindow = it }.tensor9x128
                val summary = engine.benchmarkPureInference(sample, runs = 20)
                _ui.update {
                    it.copy(
                        isBusy = false,
                        edgeBenchmark = summary,
                        statusMessage = summary?.let { s ->
                            String.format("20x Edge: %.2f ± %.2f ms (%.1f MB PSS)", s.meanPureInferMs, s.stdPureInferMs, s.meanPssMemoryMb)
                        } ?: "Benchmark failed"
                    )
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, statusMessage = "Benchmark error: ${e.message}") }
            }
        }
    }

    fun runCloudDlPrediction() {
        if (_ui.value.isBusy) return
        stopEdgeStream()
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Capturing 50 Hz window for Cloud DL...") }
            try {
                val win = collector.streamWindows().first()
                lastRawWindow = win
                val matrix = reshape9x128(win.tensor9x128)
                val api = HemsApiClient.create(_ui.value.serverUrl)

                val tNet0 = System.nanoTime()
                val resp = api.dlPredict(RemotePredictRequest(matrix))
                val rttMs = (System.nanoTime() - tNet0) / 1_000_000.0
                val pssMb = engine.readPssMemoryMb()

                if (resp.isSuccessful && resp.body() != null) {
                    val body = resp.body()!!
                    val res = CloudPredictionResult(
                        activity = body.activity,
                        confidencePct = body.confidence * 100.0,
                        probabilities = body.probabilities,
                        windowCaptureMs = win.captureDurationMs,
                        networkRttMs = rttMs,
                        serverInferenceMs = body.server_inference_ms,
                        appPssMemoryMb = pssMb
                    )
                    val rec = RunHistoryRecord(
                        id = System.currentTimeMillis(),
                        timestampMs = System.currentTimeMillis(),
                        mode = "CLOUD_DL",
                        activity = body.activity,
                        confidencePct = body.confidence * 100.0,
                        windowCaptureMs = win.captureDurationMs,
                        pureComputeMs = body.server_inference_ms,
                        networkRttMs = rttMs,
                        pssMemoryMb = pssMb,
                        setpointC = null,
                        pmv = null
                    )
                    val hist = store.appendRecord(rec)
                    _ui.update {
                        it.copy(
                            isBusy = false,
                            cloudResult = res,
                            history = hist,
                            serverOnline = true,
                            statusMessage = "Cloud DL complete (RTT ${String.format("%.1f", rttMs)} ms)"
                        )
                    }
                } else {
                    _ui.update { it.copy(isBusy = false, statusMessage = "Server HTTP ${resp.code()}") }
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, serverOnline = false, statusMessage = "Cloud error: ${e.message}") }
            }
        }
    }

    fun runCloud20xBenchmark() {
        if (_ui.value.isBusy) return
        stopEdgeStream()
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Running 20x Cloud DL benchmark...") }
            try {
                val sample = lastRawWindow?.tensor9x128 ?: collector.streamWindows().first().also { lastRawWindow = it }.tensor9x128
                val matrix = reshape9x128(sample)
                val api = HemsApiClient.create(_ui.value.serverUrl)
                val rtts = DoubleArray(20)
                val srvMs = DoubleArray(20)
                val mems = DoubleArray(20)

                for (i in 0 until 20) {
                    val t0 = System.nanoTime()
                    val resp = api.dlPredict(RemotePredictRequest(matrix))
                    val t1 = System.nanoTime()
                    if (!resp.isSuccessful || resp.body() == null) {
                        throw RuntimeException("HTTP ${resp.code()} on iteration ${i + 1}")
                    }
                    rtts[i] = (t1 - t0) / 1_000_000.0
                    srvMs[i] = resp.body()!!.server_inference_ms
                    mems[i] = engine.readPssMemoryMb()
                }
                val summary = CloudBenchmarkSummary(
                    runs = 20,
                    meanNetworkRttMs = rtts.average(),
                    stdNetworkRttMs = stdDev(rtts),
                    meanServerInferMs = srvMs.average(),
                    stdServerInferMs = stdDev(srvMs),
                    meanPssMemoryMb = mems.average()
                )
                _ui.update {
                    it.copy(
                        isBusy = false,
                        cloudBenchmark = summary,
                        serverOnline = true,
                        statusMessage = String.format("20x Cloud: %.1f ± %.1f ms RTT", summary.meanNetworkRttMs, summary.stdNetworkRttMs)
                    )
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, serverOnline = false, statusMessage = "Cloud benchmark error: ${e.message}") }
            }
        }
    }

    fun setSeason(season: String) {
        store.setSeason(season)
        comfortController = LocalComfortController(season = season)
        _ui.update { it.copy(season = season, hemsState = null) }
    }

    fun setManualOverride(enabled: Boolean) {
        _ui.update { it.copy(manualOverrideEnabled = enabled) }
    }

    fun setManualSetpoint(value: Float) {
        _ui.update { it.copy(manualSetpointC = value) }
    }

    fun updateServerUrl(url: String) {
        store.setServerUrl(url)
        _ui.update { it.copy(serverUrl = url.trim()) }
    }

    fun pingAndSyncServerInfo() {
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Connecting to FastAPI server...") }
            try {
                val api = HemsApiClient.create(_ui.value.serverUrl)
                val infoResp = api.modelInfo()
                if (infoResp.isSuccessful && infoResp.body() != null) {
                    _ui.update {
                        it.copy(
                            isBusy = false,
                            serverOnline = true,
                            serverInfo = infoResp.body(),
                            statusMessage = "Connected • Global Round #${infoResp.body()!!.round_id}"
                        )
                    }
                } else {
                    _ui.update { it.copy(isBusy = false, serverOnline = false, statusMessage = "HTTP ${infoResp.code()}") }
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, serverOnline = false, statusMessage = "Unreachable: ${e.message}") }
            }
        }
    }

    fun downloadLatestLiteModel() {
        viewModelScope.launch {
            _ui.update { it.copy(isBusy = true, statusMessage = "Downloading latest .ptl from server...") }
            try {
                val api = HemsApiClient.create(_ui.value.serverUrl)
                val resp = api.downloadLiteModel()
                val ok = resp.isSuccessful && resp.body() != null && engine.replaceModelFromStream(resp.body()!!)
                _ui.update {
                    it.copy(
                        isBusy = false,
                        isModelReady = ok || it.isModelReady,
                        modelFileKb = engine.getModelFileSizeKb(),
                        statusMessage = if (ok) "Updated .ptl model synced (${String.format("%.1f", engine.getModelFileSizeKb())} KB)" else "Model download failed"
                    )
                }
            } catch (e: Exception) {
                _ui.update { it.copy(isBusy = false, statusMessage = "Sync error: ${e.message}") }
            }
        }
    }

    fun clearHistory() {
        store.clearHistory()
        _ui.update { it.copy(history = emptyList(), statusMessage = "History cleared") }
    }

    fun exportBenchmarksAsJson(): String {
        val payload = mapOf(
            "device_model" to "${Build.MANUFACTURER} ${Build.MODEL}",
            "android_sdk" to Build.VERSION.SDK_INT,
            "model_file_kb" to _ui.value.modelFileKb,
            "edge_20x_benchmark" to _ui.value.edgeBenchmark,
            "cloud_20x_benchmark" to _ui.value.cloudBenchmark,
            "recent_runs_count" to _ui.value.history.size
        )
        return GsonBuilder().setPrettyPrinting().create().toJson(payload)
    }

    private fun reshape9x128(flat: FloatArray): List<List<Float>> =
        List(9) { ch ->
            val base = ch * 128
            List(128) { t -> flat[base + t] }
        }

    private fun stdDev(values: DoubleArray): Double {
        if (values.size <= 1) return 0.0
        val mean = values.average()
        return sqrt(values.sumOf { (it - mean) * (it - mean) } / values.size)
    }

    override fun onCleared() {
        super.onCleared()
        stopEdgeStream()
    }
}
