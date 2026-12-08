package com.example.aiot

import android.view.LayoutInflater
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

class NotificationAdapter(
    private val onClick: (NotificationEntry) -> Unit
) : RecyclerView.Adapter<NotificationAdapter.VH>() {

    private var items: List<NotificationEntry> = emptyList()

    fun submitList(newItems: List<NotificationEntry>) {
        items = newItems
        notifyDataSetChanged()
    }

    class VH(view: android.view.View) : RecyclerView.ViewHolder(view) {
        val tvType: TextView = view.findViewById(R.id.tvNotifType)
        val tvTime: TextView = view.findViewById(R.id.tvNotifTime)
        val tvContent: TextView = view.findViewById(R.id.tvNotifContent)
        val tvSuggestion: TextView = view.findViewById(R.id.tvNotifSuggestion)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val view = LayoutInflater.from(parent.context).inflate(R.layout.item_notification, parent, false)
        return VH(view)
    }

    override fun onBindViewHolder(holder: VH, position: Int) {
        val item = items[position]
        holder.tvTime.text = item.timestamp

        when (item.type) {
            "alert" -> {
                holder.tvType.text = "🔴 CẢNH BÁO KHẨN (${item.gruClass ?: "Danger"})"
                holder.tvContent.text = "Hệ thống phát hiện tình trạng nguy hiểm, đã gửi cảnh báo khẩn cấp. Bấm để xem chi tiết."
                holder.tvSuggestion.text = ""
            }
            "agent" -> {
                holder.tvType.text = "🟡 PHÂN TÍCH AI (${item.riskLevel ?: "Warning"})"
                holder.tvContent.text = item.explanation ?: ""
                holder.tvSuggestion.text = if (!item.suggestion.isNullOrEmpty()) "Đề xuất: ${item.suggestion} (bấm để xem đầy đủ)" else ""
            }
            "gru" -> {
                val icon = if (item.gruClass?.lowercase() == "danger") "🔴" else "🟡"
                holder.tvType.text = "$icon GRU: ${item.gruClass}"
                holder.tvContent.text = "Hệ thống đã chọn hành động: ${item.dqnAction ?: "--"}. Bấm để xem biểu đồ/dự báo chi tiết."
                holder.tvSuggestion.text = ""
            }
        }

        holder.itemView.setOnClickListener { onClick(item) }
    }

    override fun getItemCount(): Int = items.size
}