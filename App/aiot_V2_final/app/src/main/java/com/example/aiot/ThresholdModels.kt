package com.example.aiot

/**
 * Một khoảng giá trị cảnh báo cho 1 thông số.
 * Theo thiết kế đề tài, mỗi mức (Nguy cơ / Nguy hiểm) có thể có tối đa 2 khoảng giá trị.
 * Bản này dùng 1 khoảng (r1). Trường r2min/r2max đã để sẵn, có thể bật lên sau bằng cách
 * thêm 2 EditText nữa trong item_threshold_param.xml và lưu thêm 2 giá trị này.
 */
data class ParamThreshold(
    val r1min: Double = 0.0,
    val r1max: Double = 0.0,
    val r2min: Double? = null,
    val r2max: Double? = null
)

/** Danh sách khóa (key) thông số dùng chung cho toàn app - PHẢI khớp với key lưu trên Firebase */
object SensorKeys {
    const val AIR_TEMP = "air_temp"
    const val AIR_HUM = "air_hum"
    const val SOIL_TEMP = "soil_temp"
    const val SOIL_HUM = "soil_hum"
    const val LIGHT = "light"
    const val PH = "ph"
    const val EC = "ec"
    const val N = "n"
    const val P = "p"
    const val K = "k"

    val ALL = listOf(AIR_TEMP, AIR_HUM, SOIL_TEMP, SOIL_HUM, LIGHT, PH, EC, N, P, K)

    fun label(key: String): String = when (key) {
        AIR_TEMP -> "Nhiệt độ MT (°C)"
        AIR_HUM -> "Độ ẩm MT (%)"
        SOIL_TEMP -> "Nhiệt độ đất (°C)"
        SOIL_HUM -> "Độ ẩm đất (%)"
        LIGHT -> "Ánh sáng (lux)"
        PH -> "pH"
        EC -> "EC (mS/cm)"
        N -> "N (đạm)"
        P -> "P (lân)"
        K -> "K (kali)"
        else -> key
    }
}
