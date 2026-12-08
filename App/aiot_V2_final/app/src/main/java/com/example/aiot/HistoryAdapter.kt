package com.example.aiot

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

/** 1 dòng dữ liệu lịch sử đọc từ sensors/history/node1 */
data class HistoryEntry(
    val time: String = "",
    val airTemp: Double? = null,
    val airHum: Double? = null,
    val soilTemp: Double? = null,
    val soilHum: Double? = null,
    val light: Double? = null,
    val ph: Double? = null,
    val ec: Double? = null,
    val n: Double? = null,
    val p: Double? = null,
    val k: Double? = null
)

class HistoryAdapter(
    private val items: MutableList<HistoryEntry> = mutableListOf()
) : RecyclerView.Adapter<HistoryAdapter.ViewHolder>() {

    class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val tvTime: TextView = view.findViewById(R.id.tvHistoryTime)
        val tvSummary: TextView = view.findViewById(R.id.tvHistorySummary)
    }

    fun submitList(newItems: List<HistoryEntry>) {
        items.clear()
        items.addAll(newItems)
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_history_row, parent, false)
        return ViewHolder(view)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val item = items[position]

        holder.tvTime.text = item.time

        holder.tvSummary.text =
            "Khí ${item.airTemp ?: "--"}°C / ${item.airHum ?: "--"}%  |  " +
                    "Đất ${item.soilTemp ?: "--"}°C / ${item.soilHum ?: "--"}%  |  " +
                    "Sáng ${item.light ?: "--"} Lux  |  " +
                    "pH ${item.ph ?: "--"}  |  EC ${item.ec ?: "--"}  |  " +
                    "NPK ${item.n ?: "--"}/${item.p ?: "--"}/${item.k ?: "--"}"
    }

    override fun getItemCount(): Int = items.size
}
