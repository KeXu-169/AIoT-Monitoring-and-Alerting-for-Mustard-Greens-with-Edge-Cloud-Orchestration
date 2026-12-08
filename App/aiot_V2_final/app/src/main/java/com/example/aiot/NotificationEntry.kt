package com.example.aiot

/**
 * 1 dong trong man hinh Thong bao - gop chung ca 2 loai du lieu:
 * - Canh bao khan cap (tu collection "alerts", ung voi action P3)
 * - Giai thich AI Agent (tu collection "agent_analysis", ung voi action P2)
 * Gop lai vi ca 2 deu la "thong bao he thong" tu goc nhin nguoi dung, tranh
 * phai lam 2 man hinh rieng cho cung 1 muc dich.
 */
data class NotificationEntry(
    val timestamp: String = "",
    val type: String = "alert", // "alert" (P3), "agent" (P2), hoac "gru" (P0/P1, moi them)
    val gruClass: String? = null,
    val dqnAction: String? = null,
    val explanation: String? = null,
    val suggestion: String? = null,
    val riskLevel: String? = null,
)
