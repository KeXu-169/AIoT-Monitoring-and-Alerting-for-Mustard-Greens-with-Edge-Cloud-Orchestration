package com.example.aiot

import android.app.AlertDialog
import android.os.Bundle
import android.text.SpannableStringBuilder
import android.text.style.ForegroundColorSpan
import android.view.View
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.Query

private const val NODE_ID = "node1"
private const val PREFS_NAME = "app_prefs"
private const val KEY_CLEARED_BEFORE = "notif_cleared_before"

/**
 * Man hinh Thong bao - gop 3 nguon:
 * - "alerts" (P3, khan cap)
 * - "agent_analysis" (P2, giai thich AI)
 * - "gru_dqn_history" loc con Warning/Danger (P0/P1) - TRUOC DAY THIEU, gay
 *   hien tuong "co popup nhung khong thay trong danh sach" vi popup ban ra
 *   cho MOI lan GRU khac Normal, khong chi rieng P2/P3.
 *
 * Nut "Xoa" chi AN cac ban ghi CU HON thoi diem bam Xoa (luu moc thoi gian
 * trong SharedPreferences) - KHONG xoa du lieu that tren Firestore, giu
 * nguyen bang chung cho bao cao khoa luan.
 */
class NotificationActivity : AppCompatActivity() {

    private val db = FirebaseFirestore.getInstance()
    private lateinit var adapter: NotificationAdapter
    private var allEntries: List<NotificationEntry> = emptyList()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_notification)

        findViewById<TextView>(R.id.btnBack).setOnClickListener { finish() }

        val btnClear = findViewById<TextView>(R.id.btnClearNotif)
        btnClear.setOnClickListener { clearOldNotifications() }

        val rv = findViewById<RecyclerView>(R.id.rvNotifications)
        adapter = NotificationAdapter { entry -> onEntryClicked(entry) }
        rv.layoutManager = LinearLayoutManager(this)
        rv.adapter = adapter

        loadNotifications()
    }

    private fun onEntryClicked(entry: NotificationEntry) {
        when (entry.type) {
            "gru" -> {
                // Hien tom tat day du tai cho - doc them du lieu cam bien gan
                // nhat de giai thich CU THE (khong phai cau mau co dinh) vi
                // sao GRU danh gia bat thuong, dan toi chon action nay.
                db.collection("sensor_raw")
                    .whereEqualTo("node_id", NODE_ID)
                    .orderBy("timestamp", Query.Direction.DESCENDING)
                    .limit(1)
                    .get()
                    .addOnSuccessListener { sensorSnap ->
                        db.collection("forecast_results")
                            .whereEqualTo("node_id", NODE_ID)
                            .orderBy("timestamp", Query.Direction.DESCENDING)
                            .limit(1)
                            .get()
                            .addOnSuccessListener { forecastSnap ->
                                val sb = SpannableStringBuilder()
                                sb.append("GRU phát hiện: ${entry.gruClass}\n")
                                sb.append("Hành động hệ thống đã chọn: ${entry.dqnAction}\n\n")

                                if (!sensorSnap.isEmpty) {
                                    val doc = sensorSnap.documents[0]
                                    val airTemp = doc.getDouble("air_temp")
                                    val airHum = doc.getDouble("air_humidity")
                                    val soilTemp = doc.getDouble("soil_temp")
                                    val soilHum = doc.getDouble("soil_humidity")
                                    val ph = doc.getDouble("ph")

                                    sb.append("🔎 Tình trạng hiện tại (dữ liệu gần nhất):\n")
                                    appendColored(sb, "• Nhiệt độ khí: ${airTemp ?: "--"}°C\n",
                                        colorForValue(airTemp, 15.0..29.0, 12.0..14.0, 30.0..31.0))
                                    appendColored(sb, "• Độ ẩm khí: ${airHum ?: "--"}%\n",
                                        colorForValue(airHum, 60.0..73.0, 55.0..59.0, 74.0..80.0))
                                    appendColored(sb, "• Nhiệt độ đất: ${soilTemp ?: "--"}°C\n",
                                        colorForValue(soilTemp, 20.0..25.0, 17.0..19.0, 26.0..28.0))
                                    appendColored(sb, "• Độ ẩm đất: ${soilHum ?: "--"}%\n",
                                        colorForValue(soilHum, 15.0..25.0, 12.0..14.0, 26.0..28.0))
                                    appendColored(sb, "• pH: ${ph ?: "--"}\n",
                                        colorForValue(ph, 5.5..6.5, 5.2..5.4, 6.6..6.8))
                                    sb.append("\n→ Các yếu tố tô màu vàng/đỏ ở trên là nguyên nhân khiến GRU đánh giá ${entry.gruClass}, dẫn tới hệ thống chọn ${entry.dqnAction}.\n\n")
                                } else {
                                    sb.append("(Chưa có dữ liệu cảm biến gần đây.)\n\n")
                                }

                                if (!forecastSnap.isEmpty) {
                                    val doc = forecastSnap.documents[0]
                                    val cls = doc.getString("forecast_class") ?: "--"
                                    val score = doc.getDouble("health_score")
                                    val airTemp = doc.getDouble("air_temp")
                                    val airHum = doc.getDouble("air_humidity")
                                    val soilTemp = doc.getDouble("soil_temp")
                                    val soilHum = doc.getDouble("soil_humidity")

                                    sb.append("📈 Nếu xu hướng tiếp diễn - Dự báo LSTM (60 phút tới):\n")
                                    appendColored(sb, "• Nhiệt độ khí: ${airTemp ?: "--"}°C\n",
                                        colorForValue(airTemp, 15.0..29.0, 12.0..14.0, 30.0..31.0))
                                    appendColored(sb, "• Độ ẩm khí: ${airHum ?: "--"}%\n",
                                        colorForValue(airHum, 60.0..73.0, 55.0..59.0, 74.0..80.0))
                                    appendColored(sb, "• Nhiệt độ đất: ${soilTemp ?: "--"}°C\n",
                                        colorForValue(soilTemp, 20.0..25.0, 17.0..19.0, 26.0..28.0))
                                    appendColored(sb, "• Độ ẩm đất: ${soilHum ?: "--"}%\n",
                                        colorForValue(soilHum, 15.0..25.0, 12.0..14.0, 26.0..28.0))
                                    sb.append("\nMức nguy cơ tổng hợp dự báo: $cls (điểm: ${score ?: "--"})")
                                } else {
                                    sb.append("(Chưa có dự báo LSTM nào được lưu cho thời điểm này.)")
                                }

                                AlertDialog.Builder(this)
                                    .setTitle("Tóm tắt · ${entry.timestamp}")
                                    .setMessage(sb)
                                    .setPositiveButton("Đóng", null)
                                    .show()
                            }
                    }
            }
            "agent" -> {
                AlertDialog.Builder(this)
                    .setTitle("Phân tích AI Agent (${entry.riskLevel ?: ""})")
                    .setMessage("${entry.explanation ?: ""}\n\nĐề xuất: ${entry.suggestion ?: ""}")
                    .setPositiveButton("Đóng", null)
                    .show()
            }
            "alert" -> {
                AlertDialog.Builder(this)
                    .setTitle("Cảnh báo khẩn cấp")
                    .setMessage("GRU phát hiện: ${entry.gruClass ?: "Danger"}\nThời điểm: ${entry.timestamp}")
                    .setPositiveButton("Đóng", null)
                    .show()
            }
        }
    }

    private fun clearOldNotifications() {
        val latestTimestamp = allEntries.maxByOrNull { it.timestamp }?.timestamp
        if (latestTimestamp == null) return
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putString(KEY_CLEARED_BEFORE, latestTimestamp).apply()
        applyClearedFilter()
    }

    private fun applyClearedFilter() {
        val clearedBefore = getSharedPreferences(PREFS_NAME, MODE_PRIVATE).getString(KEY_CLEARED_BEFORE, null)
        val visible = if (clearedBefore == null) allEntries
        else allEntries.filter { it.timestamp > clearedBefore }

        adapter.submitList(visible)
        findViewById<TextView>(R.id.tvEmptyNotif).visibility =
            if (visible.isEmpty()) View.VISIBLE else View.GONE
    }

    private fun loadNotifications() {
        val alertsTask = db.collection("alerts")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(30)
            .get()

        val agentTask = db.collection("agent_analysis")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(30)
            .get()

        val gruTask = db.collection("gru_dqn_history")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(50)
            .get()

        alertsTask.addOnSuccessListener { alertDocs ->
            agentTask.addOnSuccessListener { agentDocs ->
                gruTask.addOnSuccessListener { gruDocs ->
                    val entries = mutableListOf<NotificationEntry>()

                    for (doc in alertDocs) {
                        entries.add(
                            NotificationEntry(
                                timestamp = doc.getString("timestamp") ?: "",
                                type = "alert",
                                gruClass = doc.getString("gru_class"),
                            )
                        )
                    }
                    for (doc in agentDocs) {
                        entries.add(
                            NotificationEntry(
                                timestamp = doc.getString("timestamp") ?: "",
                                type = "agent",
                                explanation = doc.getString("explanation"),
                                suggestion = doc.getString("suggestion"),
                                riskLevel = doc.getString("risk_level"),
                            )
                        )
                    }
                    for (doc in gruDocs) {
                        val cls = doc.getString("gru_class") ?: "Normal"
                        if (cls.equals("Normal", ignoreCase = true)) continue
                        entries.add(
                            NotificationEntry(
                                timestamp = doc.getString("timestamp") ?: "",
                                type = "gru",
                                gruClass = cls,
                                dqnAction = doc.getString("dqn_action"),
                            )
                        )
                    }

                    allEntries = entries.sortedByDescending { it.timestamp }
                    applyClearedFilter()
                }
            }
        }
    }

    // Khoang toi uu/canh bao/nguy hiem - dung dung theo LABELING_THRESHOLD ben
    // Cloud (03_Labeling.ipynb) de to mau dong nhat voi cach GRU/LSTM danh gia.
    private fun colorForValue(value: Double?, optimal: ClosedFloatingPointRange<Double>,
                              warnLow: ClosedFloatingPointRange<Double>, warnHigh: ClosedFloatingPointRange<Double>): Int {
        if (value == null) return 0xFF8FA694.toInt() // xam - khong co du lieu
        return when {
            value in optimal -> 0xFF2ECC71.toInt()       // xanh - binh thuong
            value in warnLow || value in warnHigh -> 0xFFFFC107.toInt() // vang - canh bao
            else -> 0xFFE74C3C.toInt()                    // do - nguy hiem
        }
    }

    private fun appendColored(sb: SpannableStringBuilder, text: String, color: Int) {
        val start = sb.length
        sb.append(text)
        sb.setSpan(ForegroundColorSpan(color), start, sb.length, SpannableStringBuilder.SPAN_EXCLUSIVE_EXCLUSIVE)
    }

    /** Giai thich ngan gon vi sao he thong chon tung loai action - dua theo
     * dung nguyen tac thiet ke DQN-CAECO (khong phai suy dien tuy tien). */
    private fun explainAction(action: String?): String {
        return when (action) {
            "P0_AUTONOMOUS" -> "Tình trạng vẫn trong tầm kiểm soát tại Edge. Hệ thống tiếp tục tự giám sát, chưa cần gọi thêm dịch vụ trên Cloud."
            "P1_FORECAST" -> "GRU phát hiện dấu hiệu bất thường mới xuất hiện. Hệ thống chủ động gọi Cloud chạy mô hình LSTM để dự báo xu hướng 60 phút tới, giúp phát hiện sớm trước khi tình trạng xấu đi thật sự."
            "P2_DECISION" -> "Tình trạng bất thường đã kéo dài qua nhiều chu kỳ liên tiếp, không phải hiện tượng tạm thời. Hệ thống gọi AI Agent để phân tích sâu và đưa ra khuyến nghị cụ thể."
            "P3_EMERGENCY" -> "GRU phát hiện mức độ nguy hiểm cao. Hệ thống lập tức gửi cảnh báo khẩn cấp, không chờ phân tích thêm vì mức độ nghiêm trọng cần xử lý ngay."
            else -> "Không xác định."
        }
    }
}