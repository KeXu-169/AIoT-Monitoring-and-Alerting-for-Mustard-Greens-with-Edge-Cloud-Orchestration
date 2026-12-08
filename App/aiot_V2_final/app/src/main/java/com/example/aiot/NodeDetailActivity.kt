package com.example.aiot

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.example.aiot.chat.CloudDiscovery
import com.github.mikephil.charting.charts.LineChart
import com.github.mikephil.charting.components.XAxis
import com.github.mikephil.charting.data.Entry
import com.github.mikephil.charting.data.LineData
import com.github.mikephil.charting.data.LineDataSet
import com.github.mikephil.charting.formatter.IndexAxisValueFormatter
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.Query
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit

private const val NODE_ID = "node1"
private const val CLOUD_PORT = 8000
// Phuong an du phong cuoi cung neu Firestore/UDP deu that bai - sua dung IP that.
private const val CLOUD_FALLBACK_HOST = "192.168.0.227"

class NodeDetailActivity : AppCompatActivity() {

    private val db = FirebaseFirestore.getInstance()
    private val historyLimit = 50L
    private lateinit var historyAdapter: HistoryAdapter

    private val client = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)  // LSTM khong co LLM, nhanh hon Chatbot nhieu
        .build()

    private lateinit var tvForecastStatus: TextView
    private lateinit var tvForecastValues: TextView
    private lateinit var btnRunForecast: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_node_detail)

        val btnBack = findViewById<TextView>(R.id.btnBack)

        val tvAirTemp = findViewById<TextView>(R.id.tvAirTemp)
        val tvAirHum = findViewById<TextView>(R.id.tvAirHum)
        val tvLight = findViewById<TextView>(R.id.tvLight)
        val tvSoilTemp = findViewById<TextView>(R.id.tvSoilTemp)
        val tvSoilHum = findViewById<TextView>(R.id.tvSoilHum)
        val tvPH = findViewById<TextView>(R.id.tvPH)
        val tvNPK = findViewById<TextView>(R.id.tvNPK)
        val tvEC = findViewById<TextView>(R.id.tvEC)

        tvForecastStatus = findViewById(R.id.tvForecastStatus)
        tvForecastValues = findViewById(R.id.tvForecastValues)
        btnRunForecast = findViewById(R.id.btnRunForecast)

        val chartTemp = findViewById<LineChart>(R.id.chartTemp)
        val chartHum = findViewById<LineChart>(R.id.chartHum)
        val chartLight = findViewById<LineChart>(R.id.chartLight)
        val chartPh = findViewById<LineChart>(R.id.chartPh)
        val chartEc = findViewById<LineChart>(R.id.chartEc)
        val chartNpk = findViewById<LineChart>(R.id.chartNpk)

        val rvHistory = findViewById<RecyclerView>(R.id.rvHistory)
        historyAdapter = HistoryAdapter()
        rvHistory.layoutManager = LinearLayoutManager(this)
        rvHistory.adapter = historyAdapter

        btnBack.setOnClickListener { finish() }
        btnRunForecast.setOnClickListener { runForecastOnDemand() }

        // ===== SO LIEU HIEN TAI =====
        val latestQuery: Query = db.collection("sensor_raw")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(1)

        latestQuery.addSnapshotListener { snapshot, _ ->
            if (snapshot == null || snapshot.isEmpty) return@addSnapshotListener
            val doc = snapshot.documents[0]

            val airTemp = doc.getDouble("air_temp")
            val airHum = doc.getDouble("air_humidity")
            val light = doc.getDouble("light")
            val soilTemp = doc.getDouble("soil_temp")
            val soilHum = doc.getDouble("soil_humidity")
            val ph = doc.getDouble("ph")
            val ec = doc.getDouble("ec")
            val n = doc.getDouble("n")
            val p = doc.getDouble("p")
            val k = doc.getDouble("k")

            tvAirTemp.text = "Nhiệt độ khí: ${airTemp ?: "--"}°C"
            tvAirHum.text = "Độ ẩm khí: ${airHum ?: "--"}%"
            tvLight.text = "Cường độ sáng: ${light ?: "--"} Lux"
            tvSoilTemp.text = "Nhiệt độ đất: ${soilTemp ?: "--"}°C"
            tvSoilHum.text = "Độ ẩm đất: ${soilHum ?: "--"}%"
            tvPH.text = "Độ pH: ${ph ?: "--"}"
            tvEC.text = "Độ dẫn điện EC: ${ec ?: "--"} mS/cm"
            tvNPK.text = "Dinh dưỡng NPK: N:$n, P:$p, K:$k"
        }

        // Luu y: KHONG con lang nghe passive forecast_results nua - the "Du
        // bao" mac dinh de trong "--" (dung placeholder co san trong layout
        // XML) moi lan vao lai man hinh nay, chi hien ket qua that khi nguoi
        // dung CHU DONG bam nut "Xem du bao moi nhat" trong PHIEN xem hien tai.

        // ===== LICH SU =====
        val historyQuery: Query = db.collection("sensor_raw")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(historyLimit)

        historyQuery.addSnapshotListener { snapshot, _ ->
            if (snapshot == null) return@addSnapshotListener
            val entries = mutableListOf<HistoryEntry>()

            for (doc in snapshot.documents) {
                entries.add(
                    HistoryEntry(
                        time = doc.getString("timestamp") ?: "",
                        airTemp = doc.getDouble("air_temp"),
                        airHum = doc.getDouble("air_humidity"),
                        soilTemp = doc.getDouble("soil_temp"),
                        soilHum = doc.getDouble("soil_humidity"),
                        light = doc.getDouble("light"),
                        ph = doc.getDouble("ph"),
                        ec = doc.getDouble("ec"),
                        n = doc.getDouble("n"),
                        p = doc.getDouble("p"),
                        k = doc.getDouble("k"),
                    )
                )
            }

            val chronological = entries.reversed()
            val timeLabels = chronological.map { shortTime(it.time) }

            setupLineChart(chartTemp, timeLabels, listOf("Khí" to chronological.map { it.airTemp }, "Đất" to chronological.map { it.soilTemp }))
            setupLineChart(chartHum, timeLabels, listOf("Khí" to chronological.map { it.airHum }, "Đất" to chronological.map { it.soilHum }))
            setupLineChart(chartLight, timeLabels, listOf("Lux" to chronological.map { it.light }))
            setupLineChart(chartPh, timeLabels, listOf("pH" to chronological.map { it.ph }))
            setupLineChart(chartEc, timeLabels, listOf("EC" to chronological.map { it.ec }))
            setupLineChart(chartNpk, timeLabels, listOf("N" to chronological.map { it.n }, "P" to chronological.map { it.p }, "K" to chronological.map { it.k }))

            historyAdapter.submitList(entries)
        }
    }

    private fun displayForecast(data: Map<String, Any?>) {
        val forecastClass = data["forecast_class"] as? String ?: "--"
        val healthScore = (data["health_score"] as? Number)?.toDouble()
        val airTemp = (data["air_temp"] as? Number)?.toDouble()
        val airHum = (data["air_humidity"] as? Number)?.toDouble()
        val soilTemp = (data["soil_temp"] as? Number)?.toDouble()
        val soilHum = (data["soil_humidity"] as? Number)?.toDouble()

        tvForecastStatus.text = "Mức nguy cơ dự báo: $forecastClass (điểm: ${healthScore ?: "--"})"
        tvForecastValues.text =
            "Nhiệt độ khí: ${airTemp ?: "--"}°C · Độ ẩm khí: ${airHum ?: "--"}%\n" +
                    "Nhiệt độ đất: ${soilTemp ?: "--"}°C · Độ ẩm đất: ${soilHum ?: "--"}%"
    }

    /**
     * Goi thang endpoint /forecast tren Cloud, KHONG phu thuoc DQN co chon
     * P1 hay khong - dung du lieu 60 mau gan nhat da thu thap duoc de chay
     * LSTM ngay lap tuc theo yeu cau chu dong cua nguoi dung.
     */
    private fun runForecastOnDemand() {
        btnRunForecast.isEnabled = false
        btnRunForecast.text = "ĐANG CHẠY DỰ BÁO..."

        Thread {
            db.collection("system_config").document("cloud_server").get()
                .addOnSuccessListener { doc ->
                    val firestoreIp = doc.getString("ip")
                    if (firestoreIp != null) {
                        callForecastEndpoint(firestoreIp) { ok -> if (!ok) tryFallback() }
                    } else {
                        tryFallback()
                    }
                }
                .addOnFailureListener { tryFallback() }
        }.start()
    }

    private fun tryFallback() {
        Thread {
            val discoveredIp = CloudDiscovery.findCloudIp(this)
            val ip = discoveredIp ?: CLOUD_FALLBACK_HOST
            callForecastEndpoint(ip) { ok ->
                if (!ok) {
                    runOnUiThread {
                        Toast.makeText(this, "Không kết nối được tới máy chủ. Vui lòng kiểm tra mạng.", Toast.LENGTH_LONG).show()
                        btnRunForecast.isEnabled = true
                        btnRunForecast.text = "XEM DỰ BÁO MỚI NHẤT"
                    }
                }
            }
        }.start()
    }

    private fun callForecastEndpoint(host: String, onDone: (Boolean) -> Unit) {
        val emptyBody = "".toRequestBody(null)
        val request = Request.Builder()
            .url("http://$host:$CLOUD_PORT/forecast?node_id=$NODE_ID")
            .post(emptyBody)
            .build()

        client.newCall(request).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: java.io.IOException) {
                onDone(false)
            }

            override fun onResponse(call: okhttp3.Call, response: okhttp3.Response) {
                response.use {
                    if (!it.isSuccessful) { onDone(false); return }
                    try {
                        val json = JSONObject(it.body?.string() ?: "{}")
                        if (json.optBoolean("ok", false)) {
                            val forecastObj = json.optJSONObject("forecast")
                            val dataMap = mutableMapOf<String, Any?>(
                                "forecast_class" to json.optString("forecast_class"),
                                "health_score" to json.optDouble("health_score"),
                                "air_temp" to forecastObj?.optDouble("air_temp"),
                                "air_humidity" to forecastObj?.optDouble("air_humidity"),
                                "soil_temp" to forecastObj?.optDouble("soil_temp"),
                                "soil_humidity" to forecastObj?.optDouble("soil_humidity"),
                            )
                            runOnUiThread {
                                displayForecast(dataMap)
                                btnRunForecast.isEnabled = true
                                btnRunForecast.text = "XEM DỰ BÁO MỚI NHẤT"
                            }
                            onDone(true)
                        } else {
                            runOnUiThread {
                                tvForecastStatus.text = "Chưa đủ dữ liệu để dự báo (cần đủ 60 mẫu gần nhất)."
                                btnRunForecast.isEnabled = true
                                btnRunForecast.text = "XEM DỰ BÁO MỚI NHẤT"
                            }
                            onDone(true)
                        }
                    } catch (e: Exception) {
                        onDone(false)
                    }
                }
            }
        })
    }

    private fun shortTime(time: String): String {
        return if (time.length >= 16) time.substring(11, 16) else time
    }

    private fun setupLineChart(
        chart: LineChart,
        xLabels: List<String>,
        seriesList: List<Pair<String, List<Double?>>>
    ) {
        val colors = listOf(0xFF2ECC71.toInt(), 0xFFFFC107.toInt(), 0xFF3498DB.toInt())

        val dataSets = seriesList.mapIndexed { index, (label, values) ->
            val points = values.mapIndexedNotNull { i, v ->
                if (v != null) Entry(i.toFloat(), v.toFloat()) else null
            }
            LineDataSet(points, label).apply {
                color = colors[index % colors.size]
                setCircleColor(colors[index % colors.size])
                circleRadius = 2.5f
                lineWidth = 2f
                setDrawValues(false)
                valueTextColor = 0xFFE2F0E5.toInt()
                highLightColor = 0xFF2ECC71.toInt()
            }
        }

        chart.data = LineData(dataSets.toList())
        chart.xAxis.apply {
            valueFormatter = IndexAxisValueFormatter(xLabels)
            position = XAxis.XAxisPosition.BOTTOM
            granularity = 1f
            textColor = 0xFF8FA694.toInt()
            setDrawGridLines(false)
            labelRotationAngle = -45f
        }
        chart.axisLeft.textColor = 0xFF8FA694.toInt()
        chart.axisRight.isEnabled = false
        chart.description.isEnabled = false
        chart.legend.textColor = 0xFFE2F0E5.toInt()
        chart.setNoDataText("Chưa có dữ liệu lịch sử")
        chart.setNoDataTextColor(0xFF8FA694.toInt())

        // Bat tooltip khi cham vao 1 diem tren bieu do.
        chart.setTouchEnabled(true)
        chart.isHighlightPerTapEnabled = true
        chart.isHighlightPerDragEnabled = true
        chart.marker = ChartMarkerView(this, R.layout.marker_view, xLabels)

        chart.invalidate()
    }
}