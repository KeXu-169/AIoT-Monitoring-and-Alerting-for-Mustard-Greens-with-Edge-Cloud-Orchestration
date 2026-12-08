package com.example.aiot.chat

data class MessageModel(
    val sender: String = "",
    val message: String = "",
    val timestamp: Long = 0
)