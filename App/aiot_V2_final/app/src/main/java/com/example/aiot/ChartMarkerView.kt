package com.example.aiot

import android.content.Context
import android.widget.TextView
import com.github.mikephil.charting.components.MarkerView
import com.github.mikephil.charting.data.Entry
import com.github.mikephil.charting.highlight.Highlight
import com.github.mikephil.charting.utils.MPPointF

/**
 * Tooltip hien khi cham vao 1 diem tren bieu do - hien ro gia tri + nhan
 * thoi gian (lay tu danh sach xLabels da dung de ve truc X).
 */
class ChartMarkerView(context: Context, layoutResource: Int, private val xLabels: List<String>) :
    MarkerView(context, layoutResource) {

    private val tvText: TextView = findViewById(R.id.tvMarkerText)

    override fun refreshContent(e: Entry?, highlight: Highlight?) {
        if (e == null) return
        val index = e.x.toInt()
        val label = xLabels.getOrNull(index) ?: ""
        tvText.text = "$label: ${String.format("%.2f", e.y)}"
        super.refreshContent(e, highlight)
    }

    override fun getOffset(): MPPointF {
        return MPPointF(-(width / 2).toFloat(), -height.toFloat() - 10f)
    }
}
