package com.example.aiot

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.TimePickerDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.core.view.GravityCompat
import com.example.aiot.databinding.ActivityMainBinding
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.ListenerRegistration
import com.google.firebase.firestore.Query
import com.google.firebase.firestore.SetOptions
import com.example.aiot.chat.CloudDiscovery
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.Calendar
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

private const val NODE_ID = "node1"
private const val NOTIF_CHANNEL_ID = "aiot_alerts"

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val db = FirebaseFirestore.getInstance()
    private val listeners = mutableListOf<ListenerRegistration>()

    private var latestValues: Map<String, Double> = emptyMap()
    private var warningThresholds: Map<String, ParamThreshold> = emptyMap()
    private var dangerThresholds: Map<String, ParamThreshold> = emptyMap()

    private var gruClass: String = "Normal"
    private var dqnAction: String = "P0_AUTONOMOUS"
    private var cloudStatus: NodeStatus = NodeStatus.NORMAL
    private var lastNotifiedTimestamp: String? = null

    private val timeoutHandler = Handler(Looper.getMainLooper())
    private val DATA_TIMEOUT_MS = 30000L

    private val timeoutRunnable = Runnable {
        binding.incHeader.bgHeader.backgroundTintList =
            ColorStateList.valueOf(Color.parseColor("#F44336"))
        binding.incHeader.tvAppTitle.text = "MAT KET NOI EDGE NODE"
        binding.incHeader.tvAppTitle.setTextColor(Color.WHITE)
        Toast.makeText(this, "Mat ket noi voi trung tam dieu khien (Raspberry Pi)!", Toast.LENGTH_SHORT).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        createNotificationChannel()
        requestNotificationPermissionIfNeeded()

        setupPlaceholderNodes()
        setupWeatherPlaceholder()
        listenSensorData()
        listenThresholds()
        lastNotifiedTimestamp = getSharedPreferences("app_prefs", MODE_PRIVATE).getString("last_notified_ts", null)
        listenGruDqnHistory()
        setupControlSwitches()
        setupTimerButtons()
        setupNodeClicks()
        setupMenu()
    }

    override fun onResume() {
        super.onResume()
        loadWeatherFromSavedAddress()
    }

    override fun onDestroy() {
        super.onDestroy()
        timeoutHandler.removeCallbacks(timeoutRunnable)
        listeners.forEach { it.remove() }
        listeners.clear()
    }

    // ===== THONG BAO CUC BO =====

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                NOTIF_CHANNEL_ID, "Cảnh báo hệ thống", NotificationManager.IMPORTANCE_HIGH
            ).apply { description = "Thông báo khi phát hiện bất thường ở vườn" }
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(channel)
        }
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
                ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 101)
            }
        }
    }

    private fun sendLocalNotification(title: String, content: String) {
        val intent = Intent(this, NotificationActivity::class.java)
        val pendingIntent = PendingIntent.getActivity(
            this, 0, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = NotificationCompat.Builder(this, NOTIF_CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle(title)
            .setContentText(content)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setContentIntent(pendingIntent)
            .setAutoCancel(true)
            .build()

        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        ) {
            androidx.core.app.NotificationManagerCompat.from(this).notify(1, notification)
        }
    }

    // ===== NODE 2/3/4 (chua co thiet bi) =====

    private fun setupPlaceholderNodes() {
        val placeholders = listOf(
            binding.incNodes.incNode2 to "NODE 2",
            binding.incNodes.incNode3 to "NODE 3",
            binding.incNodes.incNode4 to "NODE 4"
        )
        for ((node, name) in placeholders) {
            node.tvNodeName.text = name
            node.tvSoilTemp.text = "Chua kich hoat"
            node.tvSoilHumidity.text = ""
            node.tvAirTemp.text = ""
            node.tvAirHumidity.text = ""
            node.tvLight.text = ""
            node.tvPH.text = ""
            node.tvEC.text = ""
            node.tvNPK.text = ""
            node.root.setCardBackgroundColor(Color.parseColor("#BDBDBD"))
            node.root.isClickable = false
        }
    }

    // ===== WEATHER =====

    private fun setupWeatherPlaceholder() {
        binding.incWeather.tvWeatherLocation.text = "Dang xac dinh vi tri..."
        binding.incWeather.tvWeatherTemperature.text = "-- C"
        binding.incWeather.tvWeatherHumidity.text = "Do am: -- %"
        binding.incWeather.tvWeatherRain.text = "Kha nang mua: -- %"
        binding.incWeather.tvWeatherWind.text = "Gio: -- km/h"
    }

    private fun loadWeatherFromSavedAddress() {
        val uid = FirebaseAuth.getInstance().currentUser?.uid
        if (uid == null) {
            binding.incWeather.tvWeatherLocation.text = "Chua dang nhap"
            return
        }
        db.collection("users").document(uid).get()
            .addOnSuccessListener { doc ->
                val addressMap = doc.get("address") as? Map<*, *>
                val address = addressMap?.get("text") as? String
                val lat = (addressMap?.get("lat") as? Number)?.toDouble()
                val lng = (addressMap?.get("lng") as? Number)?.toDouble()

                if (address.isNullOrEmpty() || lat == null || lng == null) {
                    showNoAddress()
                    return@addOnSuccessListener
                }
                binding.incWeather.tvWeatherLocation.text = address
                binding.incWeather.tvWeatherTemperature.text = "Dang tai..."
                binding.incWeather.tvWeatherHumidity.text = "Dang tai..."

                thread {
                    val weather = WeatherApi.getCurrentWeather(latitude = lat, longitude = lng)
                    runOnUiThread {
                        if (weather == null) { showWeatherError(); return@runOnUiThread }
                        binding.incWeather.tvWeatherTemperature.text = "${formatNumber(weather.temperature)} C"
                        binding.incWeather.tvWeatherHumidity.text = "Do am: ${weather.humidity} %"
                        binding.incWeather.tvWeatherRain.text = "Kha nang mua: ${weather.rainProbability} %"
                        binding.incWeather.tvWeatherWind.text = "Gio: ${formatNumber(weather.windSpeed)} km/h"
                    }
                }
            }
            .addOnFailureListener { showNoAddress() }
    }

    private fun showNoAddress() {
        binding.incWeather.tvWeatherLocation.text = "Chua cap nhat dia chi"
        binding.incWeather.tvWeatherTemperature.text = "-- C"
        binding.incWeather.tvWeatherHumidity.text = "Do am: -- %"
        binding.incWeather.tvWeatherRain.text = "Kha nang mua: -- %"
        binding.incWeather.tvWeatherWind.text = "Gio: -- km/h"
    }

    private fun showWeatherError() {
        binding.incWeather.tvWeatherTemperature.text = "Khong lay duoc thoi tiet"
    }

    private fun formatNumber(value: Double): String {
        return if (value % 1.0 == 0.0) value.toInt().toString() else String.format("%.1f", value)
    }

    // ===== SENSOR DATA (sensor_raw) =====

    private fun listenSensorData() {
        val query: Query = db.collection("sensor_raw")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(1)

        val reg = query.addSnapshotListener { snapshot, error ->
            if (error != null || snapshot == null || snapshot.isEmpty) return@addSnapshotListener
            val doc = snapshot.documents[0]

            timeoutHandler.removeCallbacks(timeoutRunnable)
            timeoutHandler.postDelayed(timeoutRunnable, DATA_TIMEOUT_MS)

            binding.incHeader.bgHeader.backgroundTintList = null
            binding.incHeader.tvAppTitle.text = "NONG NGHIEP THONG MINH"
            binding.incHeader.tvAppTitle.setTextColor(Color.parseColor("#111111"))

            val airTemp = doc.getDouble("air_temp")
            val airHum = doc.getDouble("air_humidity")
            val soilTemp = doc.getDouble("soil_temp")
            val soilHum = doc.getDouble("soil_humidity")
            val light = doc.getDouble("light")
            val n = doc.getDouble("n")
            val p = doc.getDouble("p")
            val k = doc.getDouble("k")
            val ph = doc.getDouble("ph")
            val ec = doc.getDouble("ec")

            binding.incNodes.incNode1.tvSoilTemp.text = "Dat: ${soilTemp ?: "--"} C"
            binding.incNodes.incNode1.tvSoilHumidity.text = "Dat: ${soilHum ?: "--"} %"
            binding.incNodes.incNode1.tvAirTemp.text = "MT: ${airTemp ?: "--"} C"
            binding.incNodes.incNode1.tvAirHumidity.text = "MT: ${airHum ?: "--"} %"
            binding.incNodes.incNode1.tvLight.text = "Lux: ${light ?: "--"}"
            binding.incNodes.incNode1.tvPH.text = "pH: ${ph ?: "--"}"
            binding.incNodes.incNode1.tvEC.text = "EC: ${ec ?: "--"}"
            binding.incNodes.incNode1.tvNPK.text = "NPK: N:$n P:$p K:$k"

            val raw = mapOf(
                SensorKeys.AIR_TEMP to airTemp, SensorKeys.AIR_HUM to airHum,
                SensorKeys.SOIL_TEMP to soilTemp, SensorKeys.SOIL_HUM to soilHum,
                SensorKeys.LIGHT to light, SensorKeys.PH to ph, SensorKeys.EC to ec,
                SensorKeys.N to n, SensorKeys.P to p, SensorKeys.K to k
            )
            latestValues = raw.filterValues { it != null }.mapValues { it.value!! }
            updateNode1Color()
        }
        listeners.add(reg)
    }

    // ===== THRESHOLDS (app_settings) =====

    private fun listenThresholds() {
        val reg = db.collection("app_settings").document("thresholds_$NODE_ID")
            .addSnapshotListener { snapshot, error ->
                if (error != null || snapshot == null || !snapshot.exists()) return@addSnapshotListener
                warningThresholds = readThresholdLevel(snapshot.get("warning") as? Map<*, *>)
                dangerThresholds = readThresholdLevel(snapshot.get("danger") as? Map<*, *>)
                updateNode1Color()
            }
        listeners.add(reg)
    }

    private fun readThresholdLevel(levelMap: Map<*, *>?): Map<String, ParamThreshold> {
        val map = mutableMapOf<String, ParamThreshold>()
        if (levelMap == null) return map
        for (key in SensorKeys.ALL) {
            val t = levelMap[key] as? Map<*, *> ?: continue
            val r1min = (t["r1min"] as? Number)?.toDouble() ?: continue
            val r1max = (t["r1max"] as? Number)?.toDouble() ?: continue
            map[key] = ParamThreshold(r1min, r1max)
        }
        return map
    }

    // ===== GRU + DQN (gru_dqn_history) -> BAO NOTIFICATION =====

    private fun listenGruDqnHistory() {
        val query: Query = db.collection("gru_dqn_history")
            .whereEqualTo("node_id", NODE_ID)
            .orderBy("timestamp", Query.Direction.DESCENDING)
            .limit(1)

        val reg = query.addSnapshotListener { snapshot, error ->
            if (error != null || snapshot == null || snapshot.isEmpty) return@addSnapshotListener
            val doc = snapshot.documents[0]
            gruClass = doc.getString("gru_class") ?: "Normal"
            dqnAction = doc.getString("dqn_action") ?: "P0_AUTONOMOUS"

            val aiIcon = when (gruClass.lowercase()) { "danger" -> "🔴"; "warning" -> "🟡"; else -> "🟢" }
            binding.incNodes.incNode1.tvAiStatus.text = "$aiIcon AI: $gruClass"
            val ts = doc.getString("timestamp")

            val newStatus = when (gruClass.lowercase()) {
                "danger" -> NodeStatus.DANGER
                "warning" -> NodeStatus.WARNING
                else -> NodeStatus.NORMAL
            }

            if (newStatus != NodeStatus.NORMAL && ts != null && ts != lastNotifiedTimestamp) {
                lastNotifiedTimestamp = ts
                getSharedPreferences("app_prefs", MODE_PRIVATE).edit()
                    .putString("last_notified_ts", ts).apply()
                val title = if (newStatus == NodeStatus.DANGER) "⚠️ NGUY HIỂM" else "Cảnh báo"
                sendLocalNotification(title, "GRU phát hiện $gruClass, hệ thống đã chọn $dqnAction. Bấm để xem chi tiết.")
            }

            cloudStatus = newStatus
            binding.incNodes.incNode1.tvNodeName.text =
                if (cloudStatus != NodeStatus.NORMAL) "NODE 1 (GRU: $gruClass | DQN: $dqnAction)"
                else "NODE 1 (Luống cải A)"

            updateNode1Color()
        }
        listeners.add(reg)
    }

    // ===== MAU SAC TONG HOP =====

    private fun updateNode1Color() {
        if (latestValues.isEmpty()) return

        val thresholdEnabled = getSharedPreferences("app_prefs", MODE_PRIVATE)
            .getBoolean("threshold_enabled", false)

        val thresholdStatuses = SensorKeys.ALL.map { key ->
            NodeStatusHelper.checkParam(latestValues[key], dangerThresholds[key], warningThresholds[key])
        }
        val thresholdOnly = NodeStatusHelper.overallStatus(thresholdStatuses)
        val thresholdIcon = when (thresholdOnly) { NodeStatus.DANGER -> "🔴"; NodeStatus.WARNING -> "🟡"; else -> "🟢" }

        binding.incNodes.incNode1.tvThresholdStatus.text =
            if (thresholdEnabled) "$thresholdIcon Ngưỡng: ${thresholdOnly.name}"
            else "⚪ Ngưỡng: Đang tắt"

        val allStatuses = mutableListOf(cloudStatus)
        if (thresholdEnabled) allStatuses.addAll(thresholdStatuses)

        val overall = NodeStatusHelper.overallStatus(allStatuses)
        binding.incNodes.incNode1.root.setCardBackgroundColor(NodeStatusHelper.colorFor(overall))
    }

    // ===== GUI LENH DIEU KHIEN: TRUC TIEP TOI CLOUD, DU PHONG QUA FIRESTORE =====
    private val controlHttp by lazy {
        OkHttpClient.Builder()
            .connectTimeout(2, TimeUnit.SECONDS)
            .readTimeout(3, TimeUnit.SECONDS)
            .build()
    }

    /** Gui lenh toi Cloud (POST /control/{NODE_ID}) khi cung mang WiFi/LAN.
     * That bai (khac mang, Cloud tat, tuong lua) -> tu dong ghi Firestore
     * nhu cu; Cloud van doc duoc tu Firestore (tre toi da ~10 s). */
    private fun sendControl(data: Map<String, Any>, onDone: (() -> Unit)? = null) {
        thread {
            var sent = false
            try {
                val ip = CloudDiscovery.findCloudIp(this)
                if (ip != null) {
                    val body = JSONObject(data).toString()
                        .toRequestBody("application/json".toMediaType())
                    val req = Request.Builder()
                        .url("http://$ip:8000/control/$NODE_ID")
                        .post(body).build()
                    controlHttp.newCall(req).execute().use { sent = it.isSuccessful }
                    if (!sent) CloudDiscovery.clearCache()
                }
            } catch (e: Exception) {
                CloudDiscovery.clearCache()
            }
            if (!sent) {
                db.collection("control").document(NODE_ID).set(data, SetOptions.merge())
            }
            runOnUiThread {
                if (!sent) Toast.makeText(this, "Khong toi duoc Cloud, gui qua Firestore (cham hon)", Toast.LENGTH_SHORT).show()
                onDone?.invoke()
            }
        }
    }

    // ===== DIEU KHIEN VAN + MAI CHE =====

    private fun setupControlSwitches() {
        binding.incControl.switchPump.setOnCheckedChangeListener { _, isChecked ->
            sendControl(mapOf("pump" to if (isChecked) 1 else 0))
            Toast.makeText(this, if (isChecked) "Da bat bom" else "Da tat bom", Toast.LENGTH_SHORT).show()
        }
        binding.incControl.switchCanopy.setOnCheckedChangeListener { _, isChecked ->
            sendControl(mapOf("shade" to if (isChecked) 1 else 0))
        }
    }

    private fun setupTimerButtons() {
        binding.incControl.btnTimerPump.setOnClickListener { showTimerDialog("pump") }
        binding.incControl.btnTimerCanopy.setOnClickListener { showTimerDialog("shade") }
    }

    private fun showTimerDialog(deviceNode: String) {
        val calendar = Calendar.getInstance()
        val startDialog = TimePickerDialog(this, { _, startHour, startMinute ->
            val endDialog = TimePickerDialog(this, { _, endHour, endMinute ->
                val scheduleData = mapOf(
                    "start_hour" to startHour, "start_minute" to startMinute,
                    "end_hour" to endHour, "end_minute" to endMinute, "is_active" to true
                )
                sendControl(mapOf("${deviceNode}_schedule" to scheduleData)) {
                    val deviceName = if (deviceNode == "pump") "May bom" else "Mai che"
                    Toast.makeText(this, "Da hen gio $deviceName: Bat $startHour:$startMinute - Tat $endHour:$endMinute", Toast.LENGTH_LONG).show()
                }
            }, calendar.get(Calendar.HOUR_OF_DAY), calendar.get(Calendar.MINUTE), true)
            endDialog.setTitle("Chon gio TAT")
            endDialog.show()
        }, calendar.get(Calendar.HOUR_OF_DAY), calendar.get(Calendar.MINUTE), true)
        startDialog.setTitle("Chon gio BAT")
        startDialog.show()
    }

    // ===== TONG HOP CANH BAO CHO POPUP (khoi phuc tu app cu) =====

    private fun generateAlertMessage(): String {
        val alerts = mutableListOf<String>()

        // 1. Canh bao tu AI (GRU/DQN) - lay dung 2 bien da co san trong file nay
        if (gruClass.lowercase() == "warning" || gruClass.lowercase() == "danger") {
            alerts.add("☁️ AI: GRU phát hiện $gruClass, hệ thống đã chọn $dqnAction")
        }

        // 2. Canh bao tu Nguong nguoi dung - CHI kiem tra neu switch dang BAT
        val thresholdEnabled = getSharedPreferences("app_prefs", MODE_PRIVATE)
            .getBoolean("threshold_enabled", false)

        if (thresholdEnabled) {
            for (key in SensorKeys.ALL) {
                val value = latestValues[key]
                val status = NodeStatusHelper.checkParam(value, dangerThresholds[key], warningThresholds[key])
                if (status == NodeStatus.DANGER) {
                    alerts.add("🔴 NGUY HIỂM: ${SensorKeys.label(key)} đạt $value")
                } else if (status == NodeStatus.WARNING) {
                    alerts.add("🟡 NGUY CƠ: ${SensorKeys.label(key)} đạt $value")
                }
            }
        }

        return alerts.joinToString("\n\n-----------------\n\n")
    }

    // ===== CLICK NODE + MENU =====

    private fun setupNodeClicks() {
        binding.incNodes.incNode1.root.setOnClickListener {
            val alertMsg = generateAlertMessage()

            if (alertMsg.isNotEmpty()) {
                android.app.AlertDialog.Builder(this)
                    .setTitle("⚠️ PHÁT HIỆN BẤT THƯỜNG")
                    .setMessage(alertMsg)
                    .setPositiveButton("Xem chi tiết Node") { _, _ ->
                        val intent = Intent(this, NodeDetailActivity::class.java)
                        intent.putExtra("NODE_ID", "NODE_1")
                        startActivity(intent)
                    }
                    .setNegativeButton("Đóng", null)
                    .show()
            } else {
                val intent = Intent(this, NodeDetailActivity::class.java)
                intent.putExtra("NODE_ID", "NODE_1")
                startActivity(intent)
            }
        }

        binding.cardChatAI.setOnClickListener {
            startActivity(Intent(this, com.example.aiot.chat.ChatActivity::class.java))
        }
    }

    private fun setupMenu() {
        binding.incHeader.btnMenu.setOnClickListener {
            binding.drawerLayout.openDrawer(GravityCompat.END)
        }
        binding.navView.setNavigationItemSelectedListener { menuItem ->
            when (menuItem.itemId) {
                R.id.nav_profile -> startActivity(Intent(this, ProfileActivity::class.java))
                R.id.nav_address -> startActivity(Intent(this, AddressActivity::class.java))
                R.id.nav_disease -> startActivity(Intent(this, DiseaseListActivity::class.java))
                R.id.nav_safety -> startActivity(Intent(this, ThresholdSettingsActivity::class.java))
                R.id.nav_notification -> startActivity(Intent(this, NotificationActivity::class.java))
                R.id.nav_logout -> {
                    FirebaseAuth.getInstance().signOut()
                    val intent = Intent(this, LoginActivity::class.java)
                    intent.flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK
                    startActivity(intent)
                    finish()
                }
            }
            binding.drawerLayout.closeDrawer(GravityCompat.END)
            true
        }
    }
}