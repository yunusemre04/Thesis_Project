package com.hems.secadafedhar.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.hems.secadafedhar.hems.LiveHemsState
import com.hems.secadafedhar.ui.components.AppIcons
import com.hems.secadafedhar.ui.components.HelpBadgeButton
import com.hems.secadafedhar.viewmodel.MainUiState
import com.hems.secadafedhar.viewmodel.MainViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

private data class HelpTopic(val title: String, val body: String)

private fun friendlyActivityName(raw: String): String = when (raw.uppercase(Locale.US)) {
    "WALKING" -> "Walking"
    "WALKING_UPSTAIRS" -> "Going Upstairs"
    "WALKING_DOWNSTAIRS" -> "Going Downstairs"
    "SITTING" -> "Sitting"
    "STANDING" -> "Standing"
    "LAYING" -> "Resting / Laying"
    "JOGGING" -> "Jogging"
    else -> raw.replace("_", " ").lowercase(Locale.US).replaceFirstChar { it.uppercase() }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SecAdaApp(viewModel: MainViewModel) {
    val state by viewModel.ui.collectAsState()
    var selectedTab by remember { mutableIntStateOf(0) }
    var showFeedbackDialog by remember { mutableStateOf(false) }
    var activeHelp by remember { mutableStateOf<HelpTopic?>(null) }

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("EcoSense", fontWeight = FontWeight.ExtraBold)
                        Text(
                            text = friendlyStatus(state),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                actions = {
                    Surface(
                        color = if (state.isModelReady) MaterialTheme.colorScheme.primaryContainer
                        else MaterialTheme.colorScheme.errorContainer,
                        shape = RoundedCornerShape(999.dp),
                        modifier = Modifier.padding(end = 12.dp)
                    ) {
                        Text(
                            text = if (state.isModelReady) "Private AI Ready" else "Loading AI",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = if (state.isModelReady) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                        )
                    }
                }
            )
        },
        bottomBar = {
            NavigationBar(tonalElevation = 2.dp) {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = { Icon(Icons.Filled.Home, contentDescription = "Home") },
                    label = { Text("Home") }
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    icon = { Icon(AppIcons.Cloud, contentDescription = "Cloud") },
                    label = { Text("Cloud") }
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    icon = { Icon(AppIcons.HistoryClock, contentDescription = "History") },
                    label = { Text("History") }
                )
                NavigationBarItem(
                    selected = selectedTab == 3,
                    onClick = { selectedTab = 3 },
                    icon = { Icon(Icons.Filled.Settings, contentDescription = "System") },
                    label = { Text("System") }
                )
            }
        }
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            when (selectedTab) {
                0 -> HomeEdgeTab(
                    state = state,
                    onToggleStream = { viewModel.toggleEdgeStream() },
                    onSingleRun = { viewModel.runSingleEdgePrediction() },
                    onBenchmark = { viewModel.runEdge20xBenchmark() },
                    onFeedbackClick = { showFeedbackDialog = true },
                    onSeasonChange = { viewModel.setSeason(it) },
                    onOverrideToggle = { viewModel.setManualOverride(it) },
                    onOverrideSetpoint = { viewModel.setManualSetpoint(it) },
                    onShowHelp = { activeHelp = it }
                )
                1 -> CloudTab(
                    state = state,
                    onPredict = { viewModel.runCloudDlPrediction() },
                    onBenchmark = { viewModel.runCloud20xBenchmark() },
                    onShowHelp = { activeHelp = it }
                )
                2 -> HistoryTab(
                    state = state,
                    onExportJson = { viewModel.exportBenchmarksAsJson() },
                    onClear = { viewModel.clearHistory() },
                    onShowHelp = { activeHelp = it }
                )
                3 -> SystemTab(
                    state = state,
                    onUrlChange = { viewModel.updateServerUrl(it) },
                    onPing = { viewModel.pingAndSyncServerInfo() },
                    onDownloadWeights = { viewModel.downloadLatestLiteModel() },
                    onShowHelp = { activeHelp = it }
                )
            }
        }
    }

    // Plain-language Help Modal triggered by any "?" badge
    activeHelp?.let { topic ->
        AlertDialog(
            onDismissRequest = { activeHelp = null },
            title = { Text(topic.title, fontWeight = FontWeight.Bold) },
            text = { Text(topic.body, style = MaterialTheme.typography.bodyMedium) },
            confirmButton = {
                TextButton(onClick = { activeHelp = null }) { Text("Got it") }
            }
        )
    }

    // Friendly Activity Correction Dialog
    if (showFeedbackDialog) {
        AlertDialog(
            onDismissRequest = { showFeedbackDialog = false },
            title = { Text("Correct Your Activity", fontWeight = FontWeight.Bold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "Pick what you were actually doing. Your correction stays private on your phone to help personalize EcoSense.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    state.classNames.forEach { label ->
                        FilledTonalButton(
                            onClick = {
                                viewModel.recordUserFeedback(label)
                                showFeedbackDialog = false
                            },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(friendlyActivityName(label))
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = { showFeedbackDialog = false }) { Text("Cancel") }
            }
        )
    }
}

private fun friendlyStatus(state: MainUiState): String = when {
    state.isStreamingEdge -> "Sensing movement live • 100% private"
    state.isBusy -> "Working..."
    !state.isModelReady -> "Starting up on-device AI..."
    else -> "Smart energy & comfort • On-device"
}

// ============================================================================
// TAB 1: HOME (Edge FL + Smart Comfort + Speed & Memory)
// ============================================================================
@Composable
private fun HomeEdgeTab(
    state: MainUiState,
    onToggleStream: () -> Unit,
    onSingleRun: () -> Unit,
    onBenchmark: () -> Unit,
    onFeedbackClick: () -> Unit,
    onSeasonChange: (String) -> Unit,
    onOverrideToggle: (Boolean) -> Unit,
    onOverrideSetpoint: (Float) -> Unit,
    onShowHelp: (HelpTopic) -> Unit
) {
    var showProbabilities by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // --------------------------------------------------------------------
        // BOX 1: Activity Sensing (Live Stream & Quick Scan) + "?" Icon
        // --------------------------------------------------------------------
        Card(
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier.fillMaxWidth(),
            elevation = CardDefaults.cardElevation(defaultElevation = 3.dp)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(
                        Brush.linearGradient(
                            listOf(
                                MaterialTheme.colorScheme.primary,
                                MaterialTheme.colorScheme.secondary
                            )
                        )
                    )
                    .padding(20.dp)
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                text = "Current Activity",
                                style = MaterialTheme.typography.labelLarge,
                                color = Color.White.copy(alpha = 0.88f),
                                fontWeight = FontWeight.SemiBold
                            )
                            if (state.isBusy || state.isStreamingEdge) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(14.dp),
                                    strokeWidth = 2.dp,
                                    color = Color.White
                                )
                            }
                        }
                        HelpBadgeButton(
                            onClick = {
                                onShowHelp(
                                    HelpTopic(
                                        title = "Activity Sensing (Live & Quick Scan)",
                                        body = "EcoSense reads your phone's motion sensors to recognize everyday activities like Sitting, Walking, or Resting.\n\n" +
                                            "• Live Stream continuously tracks movement in real time and automatically skips repetitive idle moments to save battery.\n" +
                                            "• Quick Scan listens for one 2.5-second snapshot and logs the result.\n\n" +
                                            "Everything runs locally on your phone—your raw motion data never leaves your device."
                                    )
                                )
                            },
                            tint = Color.White,
                            containerColor = Color.White.copy(alpha = 0.18f),
                            borderColor = Color.White.copy(alpha = 0.45f)
                        )
                    }

                    Text(
                        text = state.edgeOutput?.let { friendlyActivityName(it.activity) } ?: "Tap to Start",
                        style = MaterialTheme.typography.headlineMedium,
                        fontWeight = FontWeight.ExtraBold,
                        color = Color.White
                    )

                    val subtitle = state.edgeOutput?.let { out ->
                        val confPct = "%.0f%% match".format(Locale.US, out.confidence * 100.0)
                        val modeTag = if (out.profile.skippedByTemporalFilter) "Battery-saver hold" else "On-device AI"
                        "$confPct  •  $modeTag"
                    } ?: "100% private on-device recognition"

                    Text(subtitle, style = MaterialTheme.typography.bodySmall, color = Color.White.copy(alpha = 0.9f))

                    Spacer(Modifier.height(2.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                        Button(
                            onClick = onToggleStream,
                            enabled = state.isModelReady && !state.isBusy,
                            shape = RoundedCornerShape(14.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color.White,
                                contentColor = Color(0xFF0F172A)
                            ),
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(
                                if (state.isStreamingEdge) Icons.Filled.Close else Icons.Filled.PlayArrow,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(if (state.isStreamingEdge) "Stop" else "Live Stream", fontWeight = FontWeight.Bold)
                        }
                        OutlinedButton(
                            onClick = onSingleRun,
                            enabled = state.isModelReady && !state.isBusy,
                            shape = RoundedCornerShape(14.dp),
                            border = BorderStroke(1.dp, Color.White.copy(alpha = 0.65f)),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Quick Scan", fontWeight = FontWeight.SemiBold)
                        }
                    }

                    // Optional expandable activity breakdown (keeps main view clean!)
                    if (state.edgeOutput != null) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .clickable { showProbabilities = !showProbabilities }
                                .padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = if (showProbabilities) "Hide activity breakdown" else "Show activity breakdown",
                                style = MaterialTheme.typography.labelMedium,
                                color = Color.White.copy(alpha = 0.88f)
                            )
                            Text(
                                text = if (showProbabilities) "▲" else "▼",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color.White.copy(alpha = 0.88f)
                            )
                        }
                        if (showProbabilities) {
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                state.edgeOutput.probabilities.entries.sortedByDescending { it.value }.forEach { (lbl, prob) ->
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                                    ) {
                                        Text(
                                            friendlyActivityName(lbl),
                                            style = MaterialTheme.typography.labelSmall,
                                            color = Color.White,
                                            modifier = Modifier.width(105.dp)
                                        )
                                        LinearProgressIndicator(
                                            progress = { prob.toFloat().coerceIn(0f, 1f) },
                                            color = Color.White,
                                            trackColor = Color.White.copy(alpha = 0.25f),
                                            modifier = Modifier
                                                .weight(1f)
                                                .height(6.dp)
                                                .clip(RoundedCornerShape(3.dp))
                                        )
                                        Text(
                                            "%.0f%%".format(Locale.US, prob * 100.0),
                                            style = MaterialTheme.typography.labelSmall,
                                            color = Color.White,
                                            modifier = Modifier.width(34.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // BOX 2: Smart Comfort & Energy (Live Thermal HEMS) + "?" Icon
        // --------------------------------------------------------------------
        CleanCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                    Text("Smart Comfort & Energy", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text(
                        "Auto thermostat guided by your activity",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                HelpBadgeButton(
                    onClick = {
                        onShowHelp(
                            HelpTopic(
                                title = "Smart Comfort & Energy (HEMS)",
                                body = "Your body generates less heat when resting or sitting and more heat when walking. EcoSense uses international thermal comfort physics (ISO 7730) to gently adjust your AC or heater setpoint so you stay comfortable without wasting electricity.\n\n" +
                                    "• Comfort Meter shows whether the room is in the ideal comfort zone (green center).\n" +
                                    "• Manual Control lets you pick your own exact target temperature anytime."
                            )
                        )
                    }
                )
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                    selected = state.season == "cooling",
                    onClick = { onSeasonChange("cooling") },
                    label = { Text("Summer Cooling") }
                )
                FilterChip(
                    selected = state.season == "heating",
                    onClick = { onSeasonChange("heating") },
                    label = { Text("Winter Heating") }
                )
            }

            val h: LiveHemsState? = state.hemsState
            if (h == null) {
                Text(
                    "Start Live Stream or Quick Scan above to see your recommended temperature, comfort meter, and live energy savings.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatTile("Target Temp", "%.1f°C".format(Locale.US, h.effectiveSetpointC), Modifier.weight(1f), highlight = true)
                    StatTile("Room Temp", "%.1f°C".format(Locale.US, h.indoorTempC), Modifier.weight(1f))
                    StatTile("HVAC Power", "%.2f kW".format(Locale.US, h.hvacPowerKw), Modifier.weight(1f))
                }

                ComfortMeterBar(pmv = h.pmv, ppdPct = h.ppdPct)

                Surface(
                    color = MaterialTheme.colorScheme.primaryContainer,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            "Live Energy Saved",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onPrimaryContainer
                        )
                        Text(
                            "%.1f%%  (%.4f kWh)".format(Locale.US, h.sessionSavingsPct, h.sessionSavingsKwh),
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.ExtraBold,
                            color = MaterialTheme.colorScheme.onPrimaryContainer
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Manual Temperature Control", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                Switch(checked = state.manualOverrideEnabled, onCheckedChange = onOverrideToggle)
            }
            if (state.manualOverrideEnabled) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("Your Setpoint", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text("%.1f°C".format(Locale.US, state.manualSetpointC), style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold)
                }
                Slider(
                    value = state.manualSetpointC,
                    onValueChange = onOverrideSetpoint,
                    valueRange = 18.0f..27.0f
                )
            }
        }

        // --------------------------------------------------------------------
        // BOX 3: Speed & Memory Profiler + "?" Icon
        // --------------------------------------------------------------------
        CleanCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                    Text("Speed & Memory", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text(
                        "On-device performance breakdown",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                HelpBadgeButton(
                    onClick = {
                        onShowHelp(
                            HelpTopic(
                                title = "Speed & Memory Profiler",
                                body = "This panel separates how long the phone listens to motion sensors (~2.56 s) from how fast the AI actually thinks (just a few milliseconds).\n\n" +
                                    "• AI Speed: Pure on-device prediction time.\n" +
                                    "• Power Saved: Share of repetitive idle frames skipped automatically.\n" +
                                    "• 20x Speed Test: Runs 20 back-to-back predictions to measure average speed and memory for benchmarking."
                            )
                        )
                    }
                )
            }

            state.edgeOutput?.profile?.let { p ->
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatTile("AI Speed", "%.2f ms".format(Locale.US, p.pureModelInferenceMs), Modifier.weight(1f), highlight = true)
                    StatTile("Sensor Listen", "%.2f s".format(Locale.US, p.windowCaptureMs / 1000.0), Modifier.weight(1f))
                }
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatTile("Memory Used", "%.0f MB".format(Locale.US, p.nativePssMemoryMb), Modifier.weight(1f))
                    StatTile("Idle Skipped", "%.0f%%".format(Locale.US, p.temporalSkipRatePct), Modifier.weight(1f))
                }
            } ?: Text(
                "Run a scan or 20x Speed Test to inspect live millisecond performance.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            state.edgeBenchmark?.let { b ->
                Surface(
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("20-Run Speed Test Result", style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold)
                        InfoRow("Average AI Speed", "%.2f ± %.2f ms".format(Locale.US, b.meanPureInferMs, b.stdPureInferMs), highlight = true)
                        InfoRow("Fastest / Slowest", "%.2f / %.2f ms".format(Locale.US, b.minPureInferMs, b.maxPureInferMs))
                        InfoRow("Average Memory", "%.1f MB".format(Locale.US, b.meanPssMemoryMb))
                    }
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                FilledTonalButton(
                    onClick = onBenchmark,
                    enabled = state.isModelReady && !state.isBusy,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("20x Speed Test")
                }
                if (state.edgeOutput != null) {
                    OutlinedButton(
                        onClick = onFeedbackClick,
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Filled.Check, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Correct Label")
                    }
                }
            }
        }
    }
}

// ============================================================================
// TAB 2: CLOUD (1 "?" Icon for the entire page)
// ============================================================================
@Composable
private fun CloudTab(
    state: MainUiState,
    onPredict: () -> Unit,
    onBenchmark: () -> Unit,
    onShowHelp: (HelpTopic) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        PageHeaderRow(
            title = "Cloud Mode",
            subtitle = "Compare server speed vs. private on-device AI",
            onHelpClick = {
                onShowHelp(
                    HelpTopic(
                        title = "Cloud Mode Comparison",
                        body = "Traditional smart-home apps send your raw motion data over Wi-Fi to a remote server for prediction.\n\n" +
                            "Use this page to test the same scan on your connected server and compare network delay + server processing against EcoSense's private on-device mode."
                    )
                )
            }
        )

        CleanCard {
            Text(
                "Send one 2.5-second motion sample to your home server to measure real network delay.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                Button(
                    onClick = onPredict,
                    enabled = !state.isBusy,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Cloud Scan", fontWeight = FontWeight.Bold)
                }
                FilledTonalButton(
                    onClick = onBenchmark,
                    enabled = !state.isBusy,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("20x Cloud Test")
                }
            }
        }

        state.cloudResult?.let { r ->
            CleanCard {
                Text(
                    friendlyActivityName(r.activity),
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.ExtraBold
                )
                Text(
                    "%.0f%% match • Processed on server".format(Locale.US, r.confidencePct),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatTile("Network Delay", "%.1f ms".format(Locale.US, r.networkRttMs), Modifier.weight(1f), highlight = true)
                    StatTile("Server AI", "%.2f ms".format(Locale.US, r.serverInferenceMs), Modifier.weight(1f))
                }
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatTile("Sensor Listen", "%.2f s".format(Locale.US, r.windowCaptureMs / 1000.0), Modifier.weight(1f))
                    StatTile("Memory Used", "%.0f MB".format(Locale.US, r.appPssMemoryMb), Modifier.weight(1f))
                }
            }
        }

        state.cloudBenchmark?.let { cb ->
            CleanCard {
                Text("20-Run Cloud Test Summary", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                InfoRow("Average Network Delay", "%.1f ± %.1f ms".format(Locale.US, cb.meanNetworkRttMs, cb.stdNetworkRttMs), highlight = true)
                InfoRow("Average Server AI", "%.2f ± %.2f ms".format(Locale.US, cb.meanServerInferMs, cb.stdServerInferMs))
                InfoRow("Average App Memory", "%.1f MB".format(Locale.US, cb.meanPssMemoryMb))
            }
        }
    }
}

// ============================================================================
// TAB 3: HISTORY (1 "?" Icon for the entire page)
// ============================================================================
@Composable
private fun HistoryTab(
    state: MainUiState,
    onExportJson: () -> String,
    onClear: () -> Unit,
    onShowHelp: (HelpTopic) -> Unit
) {
    val context = LocalContext.current
    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.US) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        PageHeaderRow(
            title = "Activity History",
            subtitle = "Saved privately on your phone",
            onHelpClick = {
                onShowHelp(
                    HelpTopic(
                        title = "Activity History & Export",
                        body = "Every Quick Scan, Cloud Scan, and manual correction is stored locally on your phone.\n\n" +
                            "Tap 'Copy Report' to copy your 20x Edge & Cloud speed benchmarks to the clipboard as clean JSON."
                    )
                )
            }
        )

        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
            Button(
                onClick = {
                    val json = onExportJson()
                    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                    cm.setPrimaryClip(ClipData.newPlainText("EcoSenseBenchmarks", json))
                    Toast.makeText(context, "Benchmark report copied!", Toast.LENGTH_SHORT).show()
                },
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.weight(1f)
            ) {
                Icon(Icons.Filled.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Copy Report")
            }
            OutlinedButton(
                onClick = onClear,
                shape = RoundedCornerShape(14.dp)
            ) {
                Icon(Icons.Filled.Delete, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("Clear")
            }
        }

        if (state.history.isEmpty()) {
            CleanCard {
                Text(
                    "No activity scans yet. Try a Quick Scan on the Home tab to start logging.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        } else {
            state.history.forEach { rec ->
                CleanCard {
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Surface(
                                color = if (rec.mode == "EDGE_FL") MaterialTheme.colorScheme.primaryContainer
                                else MaterialTheme.colorScheme.secondaryContainer,
                                shape = RoundedCornerShape(8.dp)
                            ) {
                                Text(
                                    text = if (rec.mode == "EDGE_FL") "On-Device" else "Cloud",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                )
                            }
                            Text(
                                friendlyActivityName(rec.activity),
                                fontWeight = FontWeight.Bold,
                                style = MaterialTheme.typography.titleSmall
                            )
                        }
                        Text(
                            fmt.format(Date(rec.timestampMs)),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Text(
                        text = if (rec.mode == "EDGE_FL")
                            "%.0f%% match  •  AI %.2f ms  •  %.0f MB RAM".format(Locale.US, rec.confidencePct, rec.pureComputeMs, rec.pssMemoryMb)
                        else
                            "%.0f%% match  •  Net %.1f ms  •  Server %.2f ms".format(Locale.US, rec.confidencePct, rec.networkRttMs, rec.pureComputeMs),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    rec.userCorrectedLabel?.let {
                        Text(
                            "Corrected to: ${friendlyActivityName(it)}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }
        }
    }
}

// ============================================================================
// TAB 4: SYSTEM (1 "?" Icon for the entire page)
// ============================================================================
@Composable
private fun SystemTab(
    state: MainUiState,
    onUrlChange: (String) -> Unit,
    onPing: () -> Unit,
    onDownloadWeights: () -> Unit,
    onShowHelp: (HelpTopic) -> Unit
) {
    var urlInput by remember(state.serverUrl) { mutableStateOf(state.serverUrl) }
    var showTechSpecs by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        PageHeaderRow(
            title = "System & Sync",
            subtitle = "Home server link and on-device AI updates",
            onHelpClick = {
                onShowHelp(
                    HelpTopic(
                        title = "System & AI Updates",
                        body = "Connect EcoSense to your local home server to test Cloud Mode or download the latest improved AI model.\n\n" +
                            "• Test Connection checks if your server is online.\n" +
                            "• Update AI downloads the compact 145 KB model weights over your Wi-Fi without uploading your personal sensor data."
                    )
                )
            }
        )

        CleanCard {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Home Server", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                state.serverOnline?.let { online ->
                    Surface(
                        color = if (online) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.errorContainer,
                        shape = RoundedCornerShape(999.dp)
                    ) {
                        Text(
                            text = if (online) "Connected" else "Offline",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            OutlinedTextField(
                value = urlInput,
                onValueChange = { urlInput = it },
                label = { Text("Server Address") },
                singleLine = true,
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                Button(
                    onClick = {
                        onUrlChange(urlInput)
                        onPing()
                    },
                    enabled = !state.isBusy,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.weight(1f)
                ) { Text("Test Connection") }
                FilledTonalButton(
                    onClick = {
                        onUrlChange(urlInput)
                        onDownloadWeights()
                    },
                    enabled = !state.isBusy,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.weight(1f)
                ) { Text("Update AI") }
            }

            state.serverInfo?.let { info ->
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                InfoRow("Model Version", "Round #${info.round_id}", highlight = true)
                InfoRow("Privacy Sync Group", "Min ${info.min_clients_k_min} devices")
                InfoRow("Update Compression", "${(info.compression.keep_ratio * 100).toInt()}% shared subspace")
            }
        }

        // Collapsible Technical Specs (keeps everyday view clean, still accessible for researchers!)
        CleanCard {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { showTechSpecs = !showTechSpecs },
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text("On-Device AI Specs", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text(
                        "Compact %.0f KB private model • Tap for details".format(Locale.US, state.modelFileKb),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                Text(
                    if (showTechSpecs) "▲" else "▼",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary
                )
            }
            if (showTechSpecs) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                InfoRow("Architecture", "HARNet-1D (GroupNorm)")
                InfoRow("Parameters", "37,094 (%.1f KB FP32)".format(Locale.US, state.modelFileKb))
                InfoRow("Sensor Window", "9-ch × 128 @ 50 Hz")
                InfoRow("Privacy Guard", "X25519 + Shamir SecAgg")
                InfoRow("Idle Gating", "Cosine filter (τ = 0.98)")
            }
        }
    }
}

// ============================================================================
// Reusable Clean UI Building Blocks
// ============================================================================
@Composable
private fun PageHeaderRow(
    title: String,
    subtitle: String,
    onHelpClick: () -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.ExtraBold)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        HelpBadgeButton(onClick = onHelpClick)
    }
}

@Composable
private fun CleanCard(content: @Composable ColumnScope.() -> Unit) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f)),
        tonalElevation = 1.dp,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            content = content
        )
    }
}

@Composable
private fun ComfortMeterBar(pmv: Double, ppdPct: Double) {
    val normPos = ((pmv + 1.5) / 3.0).toFloat().coerceIn(0f, 1f)
    val inComfort = abs(pmv) <= 0.50
    val statusText = when {
        inComfort -> "Comfortable"
        pmv > 0.50 -> "Warming up"
        else -> "Cooling down"
    }

    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Comfort Meter", style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold)
            Text(
                text = "$statusText  (PMV %+.2f)".format(Locale.US, pmv),
                style = MaterialTheme.typography.labelSmall,
                color = if (inComfort) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.tertiary,
                fontWeight = FontWeight.Bold
            )
        }
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxWidth()
                .height(14.dp)
                .clip(RoundedCornerShape(7.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .fillMaxWidth(0.333f)
                    .align(Alignment.Center)
                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.28f))
            )
            val markerOffset = maxWidth * normPos - 6.dp
            Box(
                modifier = Modifier
                    .offset(x = markerOffset.coerceIn(0.dp, maxWidth - 12.dp))
                    .size(12.dp)
                    .align(Alignment.CenterStart)
                    .clip(CircleShape)
                    .background(if (inComfort) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.tertiary)
            )
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Cool", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Ideal Zone (%.0f%% satisfied)".format(Locale.US, (100.0 - ppdPct).coerceIn(0.0, 100.0)), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Warm", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun StatTile(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
    highlight: Boolean = false
) {
    Surface(
        color = if (highlight) MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
        else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.7f),
        shape = RoundedCornerShape(14.dp),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
            Spacer(Modifier.height(2.dp))
            Text(
                value,
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.ExtraBold,
                color = if (highlight) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun InfoRow(label: String, value: String, highlight: Boolean = false) {
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(
            value,
            style = MaterialTheme.typography.bodySmall,
            fontWeight = if (highlight) FontWeight.Bold else FontWeight.SemiBold,
            color = if (highlight) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
        )
    }
}
