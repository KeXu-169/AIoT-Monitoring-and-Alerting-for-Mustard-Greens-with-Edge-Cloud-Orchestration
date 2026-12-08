package com.example.aiot.chat

import android.os.Bundle
import android.widget.EditText
import android.widget.ImageButton
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.example.aiot.R
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit
import com.google.firebase.firestore.FirebaseFirestore

// Cac IP nay CHI la phuong an du phong cuoi cung, dung khi CloudDiscovery
// (do tim tu dong qua UDP broadcast) that bai. Uu tien luon la tu dong tim,
// khong can sua 2 dong nay neu discovery hoat dong binh thuong.
private const val CLOUD_LAN_HOST = "192.168.0.227"
private const val CLOUD_WIFI_HOST = "192.168.0.227"
private const val CLOUD_PORT = 8000

class ChatActivity : AppCompatActivity() {

    private lateinit var rvChat: RecyclerView
    private lateinit var adapter: MessageAdapter
    private val messageList = ArrayList<MessageModel>()

    private val client = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS) // Chatbot LLM co the mat vai chuc giay
        .build()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_chat)

        rvChat = findViewById(R.id.rvChat)
        rvChat.layoutManager = LinearLayoutManager(this)
        adapter = MessageAdapter(messageList)
        rvChat.adapter = adapter

        val edtMessage = findViewById<EditText>(R.id.edtMessage)
        val btnSend = findViewById<ImageButton>(R.id.btnSend)

        addMessage("AI", "Xin chào! Hỏi tôi về cách trồng và chăm sóc cải bẹ xanh nhé.")

        btnSend.setOnClickListener {
            val question = edtMessage.text.toString().trim()
            if (question.isEmpty()) return@setOnClickListener

            addMessage("User", question)
            edtMessage.text.clear()
            sendToCloud(question)
        }
    }

    private fun getCloudIpFromFirestore(onResult: (String?) -> Unit) {
        FirebaseFirestore.getInstance()
            .collection("system_config").document("cloud_server")
            .get()
            .addOnSuccessListener { doc ->
                val ip = doc.getString("ip")
                onResult(ip)
            }
            .addOnFailureListener { onResult(null) }
    }

    private fun addMessage(sender: String, text: String) {
        messageList.add(MessageModel(sender, text, System.currentTimeMillis()))
        adapter.notifyItemInserted(messageList.size - 1)
        rvChat.scrollToPosition(messageList.size - 1)
    }

    private fun sendToCloud(question: String) {
        val historyJson = JSONArray()
        for (m in messageList.takeLast(6)) {
            val role = if (m.sender == "AI") "assistant" else "user"
            historyJson.put(JSONObject().put("role", role).put("content", m.message))
        }

        val bodyJson = JSONObject()
            .put("question", question)
            .put("history", historyJson)
            .toString()

        val mediaType = "application/json; charset=utf-8".toMediaType()
        val requestBody = bodyJson.toRequestBody(mediaType)

        // Buoc 1 (uu tien cao nhat): doc IP moi nhat tu Firestore - luon dung
        // du Cloud doi mang nao, khong can build lai app.
        getCloudIpFromFirestore { firestoreIp ->
            if (firestoreIp != null) {
                callChatEndpoint(firestoreIp, requestBody) { ok ->
                    if (!ok) tryUdpDiscoveryThenHardcoded(requestBody)
                }
            } else {
                tryUdpDiscoveryThenHardcoded(requestBody)
            }
        }
    }

    private fun tryUdpDiscoveryThenHardcoded(body: okhttp3.RequestBody) {
        Thread {
            val discoveredIp = CloudDiscovery.findCloudIp(this)
            if (discoveredIp != null) {
                callChatEndpoint(discoveredIp, body) { ok -> if (!ok) tryHardcodedHosts(body) }
            } else {
                tryHardcodedHosts(body)
            }
        }.start()
    }

    private fun tryHardcodedHosts(body: okhttp3.RequestBody) {
        callChatEndpoint(host = CLOUD_LAN_HOST, body = body) { lanOk ->
            if (!lanOk) {
                callChatEndpoint(CLOUD_WIFI_HOST, body) { wifiOk ->
                    if (!wifiOk) {
                        runOnUiThread {
                            addMessage("AI", "Không kết nối được tới máy chủ. Vui lòng kiểm tra mạng.")
                        }
                    }
                }
            }
        }
    }

    /** Goi 1 dia chi, tra ve true qua callback neu thanh cong (da hien thi cau tra loi). */
    private fun callChatEndpoint(host: String, body: okhttp3.RequestBody, onDone: (Boolean) -> Unit) {
        val request = Request.Builder()
            .url("http://$host:$CLOUD_PORT/chat")
            .post(body)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                onDone(false)
            }

            override fun onResponse(call: Call, response: okhttp3.Response) {
                response.use {
                    if (!it.isSuccessful) { onDone(false); return }
                    try {
                        val json = JSONObject(it.body?.string() ?: "{}")
                        val answer = json.optString("answer", "Xin lỗi, không nhận được câu trả lời.")
                        runOnUiThread { addMessage("AI", answer) }
                        onDone(true)
                    } catch (e: Exception) {
                        onDone(false)
                    }
                }
            }
        })
    }
}
