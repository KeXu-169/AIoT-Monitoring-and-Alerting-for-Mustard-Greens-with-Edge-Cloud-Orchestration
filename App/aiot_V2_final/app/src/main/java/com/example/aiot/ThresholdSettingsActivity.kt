package com.example.aiot

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.widget.Button
import android.widget.Switch
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.slider.RangeSlider
import com.google.firebase.firestore.FirebaseFirestore

private const val NODE_ID = "node1"

class ThresholdSettingsActivity : AppCompatActivity() {

    private data class RowViews(
        val slider: RangeSlider,
        val tvSummary: TextView,
        val segDanger1: View,
        val segWarn1: View,
        val segNormal: View,
        val segWarn2: View,
        val segDanger2: View,
        val sliderMin: Float,
        val sliderMax: Float
    )

    private val db = FirebaseFirestore.getInstance()
    private val rowMap = mutableMapOf<String, RowViews>()

    private val sliderBounds: Map<String, Pair<Float, Float>> = mapOf(
        SensorKeys.AIR_TEMP to (5f to 40f),
        SensorKeys.SOIL_TEMP to (5f to 40f),
        SensorKeys.AIR_HUM to (0f to 100f),
        SensorKeys.SOIL_HUM to (0f to 100f),
        SensorKeys.LIGHT to (0f to 10000f),
        SensorKeys.PH to (0f to 14f),
        SensorKeys.EC to (0f to 500f),
        SensorKeys.N to (0f to 100f),
        SensorKeys.P to (0f to 100f),
        SensorKeys.K to (0f to 100f)
    )

    private fun stepFor(key: String): Float = when (key) {
        SensorKeys.PH -> 0.1f
        SensorKeys.LIGHT -> 50f
        SensorKeys.EC -> 5f
        else -> 0.5f
    }

    private fun snapToStep(value: Float, min: Float, max: Float, step: Float): Float {
        if (step <= 0f) return value.coerceIn(min, max)
        val steps = Math.round((value - min) / step)
        val snapped = min + steps * step
        return snapped.coerceIn(min, max)
    }

    private fun defaultValues(min: Float, max: Float, step: Float): List<Float> {
        val range = max - min
        return listOf(
            snapToStep(min + range * 0.15f, min, max, step),
            snapToStep(min + range * 0.35f, min, max, step),
            snapToStep(min + range * 0.65f, min, max, step),
            snapToStep(min + range * 0.85f, min, max, step)
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        try {
            setContentView(R.layout.activity_threshold_settings)

            val btnBack = findViewById<TextView>(R.id.btnBack)
            val container = findViewById<LinearLayout>(R.id.containerParams)
            val btnSave = findViewById<Button>(R.id.btnSaveThresholds)

            val switchEnable = findViewById<Switch>(R.id.switchEnableThreshold)
            val prefs = getSharedPreferences("app_prefs", MODE_PRIVATE)
            switchEnable.isChecked = prefs.getBoolean("threshold_enabled", false)

            switchEnable.setOnCheckedChangeListener { _, isChecked ->
                prefs.edit().putBoolean("threshold_enabled", isChecked).apply()
            }

            btnBack.setOnClickListener { finish() }

            val inflater = LayoutInflater.from(this)
            for (key in SensorKeys.ALL) {
                val row = inflater.inflate(R.layout.item_threshold_param, container, false)
                row.findViewById<TextView>(R.id.tvParamLabel).text = SensorKeys.label(key)

                val (min, max) = sliderBounds[key] ?: (0f to 100f)

                val slider = row.findViewById<RangeSlider>(R.id.rangeSlider)
                slider.valueFrom = min
                slider.valueTo = max
                val step = stepFor(key)
                slider.stepSize = step
                slider.values = defaultValues(min, max, step)

                row.findViewById<TextView>(R.id.tvSliderMin).text = formatVal(min, key)
                row.findViewById<TextView>(R.id.tvSliderMax).text = formatVal(max, key)

                val rowViews = RowViews(
                    slider = slider,
                    tvSummary = row.findViewById(R.id.tvRangeSummary),
                    segDanger1 = row.findViewById(R.id.segDanger1),
                    segWarn1 = row.findViewById(R.id.segWarn1),
                    segNormal = row.findViewById(R.id.segNormal),
                    segWarn2 = row.findViewById(R.id.segWarn2),
                    segDanger2 = row.findViewById(R.id.segDanger2),
                    sliderMin = min,
                    sliderMax = max
                )

                rowMap[key] = rowViews

                slider.addOnChangeListener { s, _, _ ->
                    updateSummaryAndSegments(key, s.values, rowViews)
                }

                updateSummaryAndSegments(key, slider.values, rowViews)
                container.addView(row)
            }

            loadExistingThresholds()
            btnSave.setOnClickListener { saveThresholds() }

        } catch (e: Exception) {
            e.printStackTrace()
            Toast.makeText(this, "Lỗi tạo giao diện: ${e.message}", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    private fun formatVal(v: Float, key: String): String {
        return if (key == SensorKeys.PH) String.format("%.1f", v) else v.toInt().toString()
    }

    private fun updateSummaryAndSegments(key: String, values: List<Float>, row: RowViews) {
        if (values.size < 4) return
        val sorted = values.sorted()
        val (m1, m2, m3, m4) = listOf(sorted[0], sorted[1], sorted[2], sorted[3])

        row.tvSummary.text =
            "Nguy hiểm < ${formatVal(m1, key)}  |  Nguy cơ ${formatVal(m1, key)}-${formatVal(m2, key)}  |  " +
                    "Bình thường  |  Nguy cơ ${formatVal(m3, key)}-${formatVal(m4, key)}  |  Nguy hiểm > ${formatVal(m4, key)}"

        val total = (row.sliderMax - row.sliderMin).coerceAtLeast(0.0001f)
        val wDanger1 = (m1 - row.sliderMin).coerceAtLeast(0f) / total
        val wWarn1 = (m2 - m1).coerceAtLeast(0f) / total
        val wNormal = (m3 - m2).coerceAtLeast(0f) / total
        val wWarn2 = (m4 - m3).coerceAtLeast(0f) / total
        val wDanger2 = (row.sliderMax - m4).coerceAtLeast(0f) / total

        setWeight(row.segDanger1, wDanger1)
        setWeight(row.segWarn1, wWarn1)
        setWeight(row.segNormal, wNormal)
        setWeight(row.segWarn2, wWarn2)
        setWeight(row.segDanger2, wDanger2)
    }

    private fun setWeight(view: View, weight: Float) {
        val params = view.layoutParams as LinearLayout.LayoutParams
        params.weight = weight.coerceAtLeast(0.001f)
        view.layoutParams = params
    }

    private fun loadExistingThresholds() {
        db.collection("app_settings").document("thresholds_$NODE_ID").get()
            .addOnSuccessListener { snapshot ->
                if (!snapshot.exists()) return@addOnSuccessListener
                val warningMap = snapshot.get("warning") as? Map<*, *>
                val dangerMap = snapshot.get("danger") as? Map<*, *>

                for ((key, row) in rowMap) {
                    try {
                        val warn = warningMap?.get(key) as? Map<*, *>
                        val danger = dangerMap?.get(key) as? Map<*, *>

                        val m1 = (danger?.get("r1max") as? Number)?.toFloat()
                        val m2 = (warn?.get("r1max") as? Number)?.toFloat()
                        val m3 = (warn?.get("r2min") as? Number)?.toFloat()
                        val m4 = (danger?.get("r2min") as? Number)?.toFloat()

                        if (m1 != null && m2 != null && m3 != null && m4 != null) {
                            val step = row.slider.stepSize
                            val rawValues = listOf(m1, m2, m3, m4).sorted()
                            val snapped = rawValues.map { snapToStep(it, row.sliderMin, row.sliderMax, step) }.toMutableList()

                            for (i in 1 until snapped.size) {
                                if (snapped[i] <= snapped[i - 1]) snapped[i] = snapped[i - 1] + step
                            }

                            val finalValues = if (snapped.distinct().size == 4 && snapped.last() <= row.sliderMax) {
                                snapped
                            } else {
                                defaultValues(row.sliderMin, row.sliderMax, step)
                            }

                            row.slider.values = finalValues
                            updateSummaryAndSegments(key, row.slider.values, row)
                        }
                    } catch (e: Exception) {
                        e.printStackTrace()
                    }
                }
            }
    }

    private fun saveThresholds() {
        val warningData = mutableMapOf<String, Any>()
        val dangerData = mutableMapOf<String, Any>()

        for ((key, row) in rowMap) {
            val sorted = row.slider.values.sorted()
            val m1 = sorted[0]; val m2 = sorted[1]; val m3 = sorted[2]; val m4 = sorted[3]

            dangerData[key] = mapOf(
                "r1min" to row.sliderMin.toDouble(), "r1max" to m1.toDouble(),
                "r2min" to m4.toDouble(), "r2max" to row.sliderMax.toDouble()
            )
            warningData[key] = mapOf(
                "r1min" to m1.toDouble(), "r1max" to m2.toDouble(),
                "r2min" to m3.toDouble(), "r2max" to m4.toDouble()
            )
        }

        val docData = mapOf("warning" to warningData, "danger" to dangerData)
        db.collection("app_settings").document("thresholds_$NODE_ID").set(docData)
            .addOnSuccessListener {
                Toast.makeText(this, "Đã lưu ngưỡng cảnh báo", Toast.LENGTH_SHORT).show()
            }
            .addOnFailureListener { e ->
                Toast.makeText(this, "Lưu thất bại: ${e.message}", Toast.LENGTH_LONG).show()
            }
    }
}
