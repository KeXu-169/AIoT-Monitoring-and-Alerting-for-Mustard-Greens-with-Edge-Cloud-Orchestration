package com.example.aiot

/** Dữ liệu 1 bệnh, lưu tại Firebase: diseases/{id} */
data class Disease(
    var id: String = "",
    val name: String = "",
    val symptom: String = "",
    val treatment: String = ""
)
