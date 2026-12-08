package com.example.aiot

import android.graphics.Color

enum class NodeStatus { NORMAL, WARNING, DANGER, UNKNOWN }

/**
 * Xác định màu cảnh báo cho từng Node dựa trên dữ liệu cảm biến mới nhất
 * và ngưỡng đã cấu hình ở màn hình "Cài đặt ngưỡng cảnh báo".
 *
 * Nguyên tắc (đúng theo mô tả đề tài mục 3.2.2.1):
 * - Chỉ cần 1 thông số rơi vào mức Nguy hiểm -> cả Node hiển thị màu ĐỎ.
 * - Không có thông số Nguy hiểm nhưng có ít nhất 1 thông số ở mức Nguy cơ -> màu VÀNG.
 * - Tất cả thông số đều trong mức Bình thường -> màu XANH LÁ.
 * - Chưa đủ dữ liệu/ngưỡng để so sánh -> màu XÁM (chưa xác định).
 */
object NodeStatusHelper {

    fun colorFor(status: NodeStatus): Int = when (status) {
        NodeStatus.NORMAL -> Color.parseColor("#4CAF50")
        NodeStatus.WARNING -> Color.parseColor("#FFC107")
        NodeStatus.DANGER -> Color.parseColor("#F44336")
        NodeStatus.UNKNOWN -> Color.parseColor("#BDBDBD")
    }

    /** Kiểm tra 1 giá trị có rơi vào khoảng ngưỡng hay không (hỗ trợ tối đa 2 khoảng r1, r2) */
    private fun inRange(value: Double, t: ParamThreshold): Boolean {
        val inR1 = value in t.r1min..t.r1max
        val inR2 = if (t.r2min != null && t.r2max != null) value in t.r2min..t.r2max else false
        return inR1 || inR2
    }

    /** Trạng thái của 1 thông số: ưu tiên kiểm tra Nguy hiểm trước, rồi tới Nguy cơ */
    fun checkParam(value: Double?, danger: ParamThreshold?, warning: ParamThreshold?): NodeStatus {
        if (value == null) return NodeStatus.UNKNOWN
        if (danger != null && inRange(value, danger)) return NodeStatus.DANGER
        if (warning != null && inRange(value, warning)) return NodeStatus.WARNING
        return NodeStatus.NORMAL
    }

    /** Trạng thái tổng của cả Node = trạng thái xấu nhất trong các thông số */
    fun overallStatus(statuses: List<NodeStatus>): NodeStatus {
        if (statuses.isEmpty()) return NodeStatus.UNKNOWN
        if (statuses.contains(NodeStatus.DANGER)) return NodeStatus.DANGER
        if (statuses.contains(NodeStatus.WARNING)) return NodeStatus.WARNING
        return if (statuses.all { it == NodeStatus.UNKNOWN }) NodeStatus.UNKNOWN else NodeStatus.NORMAL
    }
}
