package com.hems.secadafedhar.sensor

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlin.math.sqrt

/**
 * Captures synchronized 9-channel 50 Hz raw smartphone IMU windows [9, 128]:
 *   Channels 0..2: body_acc_{x,y,z}  (TYPE_LINEAR_ACCELERATION, converted to g)
 *   Channels 3..5: body_gyro_{x,y,z} (TYPE_GYROSCOPE, rad/s)
 *   Channels 6..8: total_acc_{x,y,z} (TYPE_ACCELEROMETER, converted to g)
 *
 * Also implements the on-device 27-dim Temporal Similarity Filter (cos_sim > threshold)
 * with a bounded maxConsecutiveSkip safeguard matching fl_core/temporal_filter.py exactly.
 */
data class RawImuWindow(
    val tensor9x128: FloatArray,      // Flattened [9, 128] row-major (channel-first)
    val captureDurationMs: Double,    // Physical sensor window collection time (~2560 ms)
    val timestampMs: Long
)

class RawImuWindowCollector(
    context: Context,
    private val windowSize: Int = 128,
    private val stride: Int = 64,
    private val samplingPeriodUs: Int = 20_000 // 50 Hz
) {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val linearAcc = sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val gyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val totalAcc = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    companion object {
        private const val GRAVITY_MPS2 = 9.80665f
    }

    fun streamWindows(): Flow<RawImuWindow> = callbackFlow {
        val latestLinear = FloatArray(3)
        val latestGyro = FloatArray(3)
        val latestTotal = FloatArray(3)

        val ring = Array(9) { FloatArray(windowSize) }
        var sampleCount = 0
        var sinceEmit = 0
        var windowStartNs = System.nanoTime()

        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                when (event.sensor.type) {
                    Sensor.TYPE_LINEAR_ACCELERATION -> {
                        latestLinear[0] = event.values[0] / GRAVITY_MPS2
                        latestLinear[1] = event.values[1] / GRAVITY_MPS2
                        latestLinear[2] = event.values[2] / GRAVITY_MPS2
                    }
                    Sensor.TYPE_GYROSCOPE -> {
                        latestGyro[0] = event.values[0]
                        latestGyro[1] = event.values[1]
                        latestGyro[2] = event.values[2]
                    }
                    Sensor.TYPE_ACCELEROMETER -> {
                        latestTotal[0] = event.values[0] / GRAVITY_MPS2
                        latestTotal[1] = event.values[1] / GRAVITY_MPS2
                        latestTotal[2] = event.values[2] / GRAVITY_MPS2

                        // Clock window ingestion on accelerometer ticks (50 Hz)
                        val idx = sampleCount % windowSize
                        for (c in 0..2) ring[c][idx] = latestLinear[c]
                        for (c in 0..2) ring[3 + c][idx] = latestGyro[c]
                        for (c in 0..2) ring[6 + c][idx] = latestTotal[c]

                        sampleCount++
                        sinceEmit++

                        if (sampleCount >= windowSize && sinceEmit >= stride) {
                            val nowNs = System.nanoTime()
                            val captureMs = (nowNs - windowStartNs) / 1_000_000.0
                            windowStartNs = nowNs
                            sinceEmit = 0

                            // Copy chronologically ordered [9, 128] into contiguous FloatArray
                            val out = FloatArray(9 * windowSize)
                            val startIdx = sampleCount % windowSize
                            for (ch in 0 until 9) {
                                val base = ch * windowSize
                                for (t in 0 until windowSize) {
                                    out[base + t] = ring[ch][(startIdx + t) % windowSize]
                                }
                            }
                            trySend(RawImuWindow(out, captureMs, System.currentTimeMillis()))
                        }
                    }
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }

        linearAcc?.let { sensorManager.registerListener(listener, it, samplingPeriodUs) }
        gyro?.let { sensorManager.registerListener(listener, it, samplingPeriodUs) }
        totalAcc?.let { sensorManager.registerListener(listener, it, samplingPeriodUs) }

        awaitClose { sensorManager.unregisterListener(listener) }
    }
}

/**
 * On-device Temporal Similarity Filter matching fl_core/temporal_filter.py.
 */
class OnDeviceTemporalFilter(
    private val threshold: Float = 0.98f,
    private val maxConsecutiveSkip: Int = 10
) {
    private var lastRetainedSig: FloatArray? = null
    private var consecutiveSkips: Int = 0
    var totalWindows: Int = 0
        private set
    var skippedWindows: Int = 0
        private set

    fun shouldProcessWindow(normTensor9x128: FloatArray): Boolean {
        totalWindows++
        val sig = computeSignature27(normTensor9x128)
        val prev = lastRetainedSig
        if (prev == null) {
            lastRetainedSig = sig
            consecutiveSkips = 0
            return true
        }

        var dot = 0f
        for (i in sig.indices) dot += sig[i] * prev[i]

        return if (dot > threshold && consecutiveSkips < maxConsecutiveSkip) {
            consecutiveSkips++
            skippedWindows++
            false
        } else {
            lastRetainedSig = sig
            consecutiveSkips = 0
            true
        }
    }

    fun skippedRatioPct(): Double =
        if (totalWindows == 0) 0.0 else (skippedWindows.toDouble() / totalWindows) * 100.0

    private fun computeSignature27(tensor: FloatArray): FloatArray {
        val sig = FloatArray(27)
        val tLen = 128
        var normSq = 0f
        for (c in 0 until 9) {
            val offset = c * tLen
            var sum = 0f
            var sqSum = 0f
            for (t in 0 until tLen) {
                val v = tensor[offset + t]
                sum += v
                sqSum += v * v
            }
            val mean = sum / tLen
            val rms = sqrt((sqSum / tLen).coerceAtLeast(1e-12f))
            var varSum = 0f
            for (t in 0 until tLen) {
                val d = tensor[offset + t] - mean
                varSum += d * d
            }
            val std = sqrt((varSum / tLen).coerceAtLeast(1e-12f))
            sig[c] = mean
            sig[9 + c] = std
            sig[18 + c] = rms
            normSq += mean * mean + std * std + rms * rms
        }
        val norm = sqrt(normSq.coerceAtLeast(1e-12f))
        for (i in sig.indices) sig[i] /= norm
        return sig
    }
}
