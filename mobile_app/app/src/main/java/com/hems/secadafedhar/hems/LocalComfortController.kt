package com.hems.secadafedhar.hems

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Live On-Device ISO 7730 / ASHRAE 55 Thermal Comfort & Dynamic HEMS State Estimator.
 * Replaces the hardcoded v1 UI strings ("11.20 kWh", "α = 0.6") with real-time physics
 * computed dynamically from live HAR predictions and user manual override preferences.
 */
data class LiveHemsState(
    val activity: String,
    val metabolicRateMet: Double,
    val optimalSetpointC: Double,
    val effectiveSetpointC: Double,
    val manualOverrideActive: Boolean,
    val indoorTempC: Double,
    val pmv: Double,
    val ppdPct: Double,
    val hvacPowerKw: Double,
    val sessionSavingsKwh: Double,
    val sessionSavingsPct: Double
)

class LocalComfortController(
    private val season: String = "cooling",
    private val outdoorTempC: Double = 32.0,
    private val rhPct: Double = 50.0
) {
    private val metTable = mapOf(
        "LAYING" to 0.80,
        "SITTING" to 1.10,
        "STANDING" to 1.40,
        "WALKING" to 2.40,
        "WALKING_DOWNSTAIRS" to 2.80,
        "WALKING_UPSTAIRS" to 3.60,
        "JOGGING" to 4.20
    )

    private var indoorTempC: Double = if (season == "cooling") 24.5 else 20.5
    private var staticIndoorTempC: Double = indoorTempC
    private var cumAdaptiveKwh: Double = 0.0
    private var cumStaticKwh: Double = 0.0

    fun updateFromPrediction(
        activity: String,
        dtSeconds: Double = 1.28,
        manualOverrideSetpointC: Double? = null
    ): LiveHemsState {
        val met = metTable[activity.uppercase()] ?: 1.10
        val clo = if (season == "cooling") 0.50 else 1.00
        val targetPmv = if (season == "cooling") 0.30 else -0.30

        val optSetpoint = solveOptimalSetpoint(met, clo, targetPmv)
        val effectiveSetpoint = manualOverrideSetpointC ?: optSetpoint
        val staticSetpoint = if (season == "cooling") 22.5 else 22.0

        // Lightweight 1st-order thermal response matching 2R2C zone time constant for UI preview
        val tauSec = 1800.0
        val pAdaKw = computeInverterPowerKw(indoorTempC, effectiveSetpoint)
        val pStatKw = computeInverterPowerKw(staticIndoorTempC, staticSetpoint)

        val alpha = (dtSeconds / tauSec).coerceIn(0.0, 0.2)
        indoorTempC += alpha * (effectiveSetpoint - indoorTempC) + 0.02 * alpha * (outdoorTempC - indoorTempC)
        staticIndoorTempC += alpha * (staticSetpoint - staticIndoorTempC) + 0.02 * alpha * (outdoorTempC - staticIndoorTempC)

        cumAdaptiveKwh += pAdaKw * (dtSeconds / 3600.0)
        cumStaticKwh += pStatKw * (dtSeconds / 3600.0)

        val savingsKwh = (cumStaticKwh - cumAdaptiveKwh).coerceAtLeast(0.0)
        val savingsPct = if (cumStaticKwh > 1e-6) (savingsKwh / cumStaticKwh) * 100.0 else 0.0

        val (pmv, ppd) = computePmvPpd(indoorTempC, indoorTempC, rhPct, 0.12, met, clo)

        return LiveHemsState(
            activity = activity,
            metabolicRateMet = met,
            optimalSetpointC = optSetpoint,
            effectiveSetpointC = effectiveSetpoint,
            manualOverrideActive = manualOverrideSetpointC != null,
            indoorTempC = indoorTempC,
            pmv = pmv,
            ppdPct = ppd,
            hvacPowerKw = pAdaKw,
            sessionSavingsKwh = savingsKwh,
            sessionSavingsPct = savingsPct
        )
    }

    private fun computeInverterPowerKw(tIn: Double, tSet: Double): Double {
        val err = if (season == "cooling") (tIn - tSet) else (tSet - tIn)
        val frac = ((err - 0.2) * 0.45).coerceIn(0.0, 1.0)
        val cop = if (season == "cooling") 3.2 else 3.0
        return (frac * 5.5 / cop) + if (frac > 0.01) 0.035 else 0.005
    }

    private fun solveOptimalSetpoint(met: Double, clo: Double, targetPmv: Double): Double {
        var lo = 16.0
        var hi = 30.0
        repeat(28) {
            val mid = 0.5 * (lo + hi)
            val (pmv, _) = computePmvPpd(mid, mid, rhPct, 0.12, met, clo)
            if (pmv < targetPmv) lo = mid else hi = mid
        }
        val bounds = if (season == "cooling") 21.5..26.8 else 18.5..22.5
        return (0.5 * (lo + hi)).coerceIn(bounds)
    }

    private fun computePmvPpd(
        tAir: Double, tRad: Double, rh: Double, vAir: Double, met: Double, clo: Double
    ): Pair<Double, Double> {
        val pa = rh * 10.0 * exp(16.6536 - 4030.183 / (tAir + 235.0))
        val icl = 0.155 * clo
        val m = met * 58.15
        val fcl = if (icl <= 0.078) 1.0 + 1.29 * icl else 1.05 + 0.645 * icl
        val hcf = 12.1 * sqrt(vAir.coerceAtLeast(1e-4))
        val taa = tAir + 273.15
        val tra = tRad + 273.15
        val tcla = taa + (35.5 - tAir) / (3.5 * icl + 0.1)
        val p1 = icl * fcl
        val p2 = p1 * 3.96
        val p3 = p1 * 100.0
        val p4 = p1 * taa
        val p5 = 308.7 - 0.028 * m + p2 * (tra / 100.0).pow(4)

        var xn = tcla / 100.0
        var xf = xn
        var hc = hcf
        repeat(60) {
            xf = 0.5 * (xf + xn)
            val hcn = 2.38 * abs(100.0 * xf - taa).pow(0.25)
            hc = if (hcf > hcn) hcf else hcn
            xn = (p5 + p4 * hc - p2 * xf.pow(4)) / (100.0 + p3 * hc)
        }
        val tcl = 100.0 * xn - 273.15
        val hl1 = 3.05e-3 * (5733.0 - 6.99 * m - pa)
        val hl2 = if (m > 58.15) 0.42 * (m - 58.15) else 0.0
        val hl3 = 1.7e-5 * m * (5867.0 - pa)
        val hl4 = 0.0014 * m * (34.0 - tAir)
        val hl5 = 3.96 * fcl * (xn.pow(4) - (tra / 100.0).pow(4))
        val hl6 = fcl * hc * (tcl - tAir)
        val ts = 0.303 * exp(-0.036 * m) + 0.028
        val pmv = ts * (m - hl1 - hl2 - hl3 - hl4 - hl5 - hl6)
        val ppd = 100.0 - 95.0 * exp(-0.03353 * pmv.pow(4) - 0.2179 * pmv.pow(2))
        return pmv to ppd
    }
}
