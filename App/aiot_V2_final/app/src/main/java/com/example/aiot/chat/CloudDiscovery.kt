package com.example.aiot.chat

import android.content.Context
import android.net.wifi.WifiManager
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress

/**
 * Tu dong do tim IP thuc te cua Cloud server trong cung mang LAN, thay vi
 * hardcode 1 dia chi IP co dinh (de gay loi khi doi mang/doi router).
 *
 * Co che: gui 1 goi UDP broadcast (toi tat ca thiet bi trong mang) mang noi
 * dung "AIOT_DISCOVER" toi port 8001. Cloud server (cloud_server_run.py) luon
 * lang nghe port nay, nhan duoc dung noi dung se tra loi lai dia chi that cua
 * no. App nhan phan hoi dau tien -> dung IP do de goi /chat.
 *
 * Dieu kien: dien thoai va PC phai dang ket noi CUNG 1 mang WiFi/LAN
 * (broadcast khong vuot qua duoc ranh gioi router/mang khac nhau).
 */
object CloudDiscovery {
    private const val DISCOVERY_PORT = 8001
    private const val MAGIC = "AIOT_DISCOVER"
    private const val TIMEOUT_MS = 2000

    private var cachedIp: String? = null

    /** Goi tren background thread (KHONG duoc goi tren main thread). Tra ve
     * IP Cloud tim duoc, hoac null neu khong tim thay trong TIMEOUT_MS. */
    fun findCloudIp(context: Context): String? {
        cachedIp?.let { return it }

        var socket: DatagramSocket? = null
        return try {
            socket = DatagramSocket()
            socket.broadcast = true
            socket.soTimeout = TIMEOUT_MS

            val broadcastAddress = getBroadcastAddress(context)
            val sendData = MAGIC.toByteArray()
            val sendPacket = DatagramPacket(sendData, sendData.size, broadcastAddress, DISCOVERY_PORT)
            socket.send(sendPacket)

            val buffer = ByteArray(256)
            val receivePacket = DatagramPacket(buffer, buffer.size)
            socket.receive(receivePacket)

            val ip = receivePacket.address.hostAddress
            cachedIp = ip
            ip
        } catch (e: Exception) {
            null
        } finally {
            socket?.close()
        }
    }

    /** Xoa cache khi can dong lai (vd sau khi doi mang). */
    fun clearCache() {
        cachedIp = null
    }

    private fun getBroadcastAddress(context: Context): InetAddress {
        val wifi = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        val dhcp = wifi.dhcpInfo
        val broadcast = (dhcp.ipAddress and dhcp.netmask) or dhcp.netmask.inv()
        val quads = ByteArray(4)
        for (k in 0..3) {
            quads[k] = ((broadcast shr (k * 8)) and 0xFF).toByte()
        }
        return InetAddress.getByAddress(quads)
    }
}
