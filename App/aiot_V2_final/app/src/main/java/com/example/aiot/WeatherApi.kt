package com.example.aiot

import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

// =============================================================
// WeatherApi - PHIÊN BẢN MIỄN PHÍ (KHÔNG CẦN BILLING)
//
// - Geocode địa chỉ -> tọa độ : Nominatim (OpenStreetMap)
//   https://nominatim.org/release-docs/latest/api/Search/
// - Lấy thời tiết hiện tại    : Open-Meteo
//   https://open-meteo.com/en/docs
//
// Cả hai đều KHÔNG cần API key, KHÔNG cần tài khoản thanh toán.
// Nominatim yêu cầu bắt buộc phải gửi kèm User-Agent định danh app
// (theo chính sách sử dụng của họ), nếu không sẽ bị chặn.
// =============================================================
object WeatherApi {

    // Đổi thành tên app/email liên hệ thật của bạn theo yêu cầu của Nominatim
    private const val USER_AGENT = "SmartFarmAIApp/1.0 (lochuynh692004@gmail.com)"

    // =========================================================
    // GEOCODING
    // Địa chỉ (text) -> Latitude + Longitude
    // Dùng Nominatim (OpenStreetMap) - miễn phí, không cần key
    // =========================================================
    fun geocodeAddress(address: String): Pair<Double, Double>? {
        return try {

            val encodedAddress = URLEncoder.encode(address, "UTF-8")

            val urlString =
                "https://nominatim.openstreetmap.org/search" +
                        "?q=$encodedAddress" +
                        "&format=json" +
                        "&limit=1"

            val connection = URL(urlString).openConnection() as HttpURLConnection
            connection.requestMethod = "GET"
            connection.connectTimeout = 10000
            connection.readTimeout = 10000
            // Bắt buộc phải có User-Agent, nếu không Nominatim sẽ từ chối request
            connection.setRequestProperty("User-Agent", USER_AGENT)

            val responseCode = connection.responseCode

            val stream =
                if (responseCode in 200..299) connection.inputStream
                else connection.errorStream

            val response = stream.bufferedReader().use { it.readText() }
            connection.disconnect()

            if (responseCode !in 200..299) {
                android.util.Log.e("WeatherApi", "Geocode HTTP $responseCode: $response")
                return null
            }

            val results = org.json.JSONArray(response)

            if (results.length() == 0) {
                android.util.Log.e("WeatherApi", "Geocode: không tìm thấy kết quả cho '$address'")
                return null
            }

            val first = results.getJSONObject(0)
            val lat = first.getString("lat").toDouble()
            val lng = first.getString("lon").toDouble()

            Pair(lat, lng)

        } catch (e: Exception) {
            android.util.Log.e("WeatherApi", "Geocode exception: ${e.message}", e)
            null
        }
    }

    // =========================================================
    // WEATHER
    // Latitude + Longitude -> Thời tiết hiện tại
    // Dùng Open-Meteo - miễn phí, không cần key
    // =========================================================
    fun getCurrentWeather(
        latitude: Double,
        longitude: Double
    ): WeatherData? {
        return try {

            val urlString =
                "https://api.open-meteo.com/v1/forecast" +
                        "?latitude=$latitude" +
                        "&longitude=$longitude" +
                        "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m" +
                        "&hourly=precipitation_probability" +
                        "&timezone=auto"

            val connection = URL(urlString).openConnection() as HttpURLConnection
            connection.requestMethod = "GET"
            connection.connectTimeout = 10000
            connection.readTimeout = 10000

            val responseCode = connection.responseCode

            val stream =
                if (responseCode in 200..299) connection.inputStream
                else connection.errorStream

            val response = stream.bufferedReader().use { it.readText() }
            connection.disconnect()

            if (responseCode !in 200..299) {
                android.util.Log.e("WeatherApi", "Weather HTTP $responseCode: $response")
                return null
            }

            val json = JSONObject(response)

            // ==============================
            // DỮ LIỆU HIỆN TẠI
            // ==============================
            val current = json.getJSONObject("current")

            val temperature = current.getDouble("temperature_2m")
            val humidity = current.getInt("relative_humidity_2m")
            val windSpeed = current.getDouble("wind_speed_10m")

            // ==============================
            // KHẢ NĂNG MƯA
            // Open-Meteo không có "current" cho precipitation_probability,
            // nên lấy giá trị giờ gần nhất trong mảng hourly
            // ==============================
            val rainProbability =
                try {
                    val hourly = json.getJSONObject("hourly")
                    val probs = hourly.getJSONArray("precipitation_probability")
                    if (probs.length() > 0) probs.getInt(0) else 0
                } catch (e: Exception) {
                    0
                }

            // Open-Meteo bản miễn phí không trả mô tả thời tiết dạng text tiếng Việt,
            // nên để trống / tự map weather_code nếu muốn mô tả chi tiết hơn
            val description = "Cập nhật từ Open-Meteo"

            WeatherData(
                temperature = temperature,
                humidity = humidity,
                rainProbability = rainProbability,
                windSpeed = windSpeed,
                description = description
            )

        } catch (e: Exception) {
            android.util.Log.e("WeatherApi", "Weather exception: ${e.message}", e)
            null
        }
    }
}

// =========================================================
// DATA CLASS
// =========================================================
data class WeatherData(
    val temperature: Double,
    val humidity: Int,
    val rainProbability: Int,
    val windSpeed: Double,
    val description: String
)