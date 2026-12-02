package com.hems.secadafedhar.network

import okhttp3.OkHttpClient
import okhttp3.ResponseBody
import retrofit2.Response
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import retrofit2.http.Body
import retrofit2.http.GET
import retrofit2.http.POST
import retrofit2.http.Streaming
import java.util.concurrent.TimeUnit

data class HealthResponse(
    val status: String,
    val round_id: Int
)

data class CompressionInfoDto(
    val mode: String,
    val keep_ratio: Double,
    val quant_bits: Int,
    val subspace_dim: Int
)

data class ModelSummaryDto(
    val model_name: String,
    val trainable_params: Int,
    val fp32_kb: Double,
    val torchscript_bytes: Int
)

data class ServerModelInfoResponse(
    val round_id: Int,
    val min_clients_k_min: Int,
    val compression: CompressionInfoDto,
    val pending_plain_updates: Int,
    val secagg_registered_clients: Int,
    val class_names: List<String>,
    val model_summary: ModelSummaryDto
)

data class RemotePredictRequest(val window: List<List<Float>>)

data class RemotePredictResponse(
    val activity: String,
    val class_index: Int,
    val confidence: Double,
    val probabilities: Map<String, Double>,
    val server_inference_ms: Double
)

data class HemsTelemetryReq(
    val activity: String,
    val t_out_c: Double = 32.0,
    val rh_pct: Double = 50.0,
    val season: String = "cooling",
    val manual_override_setpoint: Double? = null
)

data class HemsTelemetryResp(
    val activity: String,
    val metabolic_rate_met: Double,
    val optimal_setpoint_c: Double,
    val indoor_temp_c: Double,
    val pmv: Double,
    val ppd_pct: Double,
    val hvac_power_kw: Double,
    val session_savings_kwh: Double,
    val session_savings_pct: Double
)

interface SecAdaApi {
    @GET("health")
    suspend fun health(): Response<HealthResponse>

    @GET("api/v2/model/info")
    suspend fun modelInfo(): Response<ServerModelInfoResponse>

    @Streaming
    @GET("api/v2/model/download-lite")
    suspend fun downloadLiteModel(): Response<ResponseBody>

    @POST("api/v2/dl/predict")
    suspend fun dlPredict(@Body req: RemotePredictRequest): Response<RemotePredictResponse>

    @POST("api/v2/hems/telemetry")
    suspend fun hemsTelemetry(@Body req: HemsTelemetryReq): Response<HemsTelemetryResp>
}

object HemsApiClient {
    fun create(baseUrl: String): SecAdaApi {
        val normalized = if (baseUrl.endsWith("/")) baseUrl else "$baseUrl/"
        val client = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .build()

        return Retrofit.Builder()
            .baseUrl(normalized)
            .client(client)
            .addConverterFactory(GsonConverterFactory.create())
            .build()
            .create(SecAdaApi::class.java)
    }
}
