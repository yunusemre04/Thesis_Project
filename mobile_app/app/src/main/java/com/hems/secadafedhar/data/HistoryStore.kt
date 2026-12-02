package com.hems.secadafedhar.data

import android.content.Context
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken

data class RunHistoryRecord(
    val id: Long,
    val timestampMs: Long,
    val mode: String, // "EDGE_FL" or "CLOUD_DL"
    val activity: String,
    val confidencePct: Double,
    val windowCaptureMs: Double,
    val pureComputeMs: Double,
    val networkRttMs: Double,
    val pssMemoryMb: Double,
    val setpointC: Double?,
    val pmv: Double?,
    val userCorrectedLabel: String? = null
)

/**
 * Zero-bloat local persistence using SharedPreferences + Gson (avoids Room/DataStore APK overhead).
 */
class HistoryStore(context: Context) {
    private val prefs = context.getSharedPreferences("secada_fedhar_prefs", Context.MODE_PRIVATE)
    private val gson = Gson()

    companion object {
        private const val KEY_HISTORY = "run_history_v2"
        private const val KEY_SERVER_URL = "server_base_url"
        private const val KEY_SEASON = "hems_season"
        private const val MAX_RECORDS = 100
        const val DEFAULT_SERVER_URL = "http://192.168.1.100:8000/"
    }

    fun getServerUrl(): String = prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL) ?: DEFAULT_SERVER_URL
    fun setServerUrl(url: String) = prefs.edit().putString(KEY_SERVER_URL, url.trim()).apply()

    fun getSeason(): String = prefs.getString(KEY_SEASON, "cooling") ?: "cooling"
    fun setSeason(season: String) = prefs.edit().putString(KEY_SEASON, season).apply()

    fun loadHistory(): List<RunHistoryRecord> {
        val raw = prefs.getString(KEY_HISTORY, null) ?: return emptyList()
        return try {
            val type = object : TypeToken<List<RunHistoryRecord>>() {}.type
            gson.fromJson(raw, type) ?: emptyList()
        } catch (e: Exception) {
            emptyList()
        }
    }

    fun appendRecord(record: RunHistoryRecord): List<RunHistoryRecord> {
        val updated = (listOf(record) + loadHistory()).take(MAX_RECORDS)
        prefs.edit().putString(KEY_HISTORY, gson.toJson(updated)).apply()
        return updated
    }

    fun clearHistory() {
        prefs.edit().remove(KEY_HISTORY).apply()
    }
}
