package com.example.aiot

import android.Manifest
import android.content.pm.PackageManager
import android.location.LocationManager
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import kotlin.concurrent.thread

class AddressActivity : AppCompatActivity() {

    private val db = FirebaseFirestore.getInstance()
    private lateinit var userDocId: String

    private lateinit var edtAddress: EditText
    private lateinit var tvCurrentAddress: TextView

    private var lastLat: Double? = null
    private var lastLng: Double? = null

    private val requestLocationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) fetchCurrentLocation()
            else Toast.makeText(this, "Cần cấp quyền vị trí", Toast.LENGTH_SHORT).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_address)

        val uid = FirebaseAuth.getInstance().currentUser?.uid
        if (uid == null) {
            Toast.makeText(this, "Vui lòng đăng nhập lại", Toast.LENGTH_SHORT).show()
            finish()
            return
        }
        userDocId = uid

        val btnBack = findViewById<TextView>(R.id.btnBack)
        edtAddress = findViewById(R.id.edtAddress)
        tvCurrentAddress = findViewById(R.id.tvCurrentAddress)
        val btnDeleteAddress = findViewById<TextView>(R.id.btnDeleteAddress)
        val btnUseLocation = findViewById<Button>(R.id.btnUseLocation)
        val btnSaveAddress = findViewById<Button>(R.id.btnSaveAddress)

        btnBack.setOnClickListener { finish() }

        loadSavedAddress()

        btnDeleteAddress.setOnClickListener {
            db.collection("users").document(userDocId)
                .update("address", com.google.firebase.firestore.FieldValue.delete())
                .addOnSuccessListener {
                    tvCurrentAddress.text = "Chưa cập nhật địa chỉ"
                    edtAddress.text.clear()
                    lastLat = null
                    lastLng = null
                    Toast.makeText(this, "Đã xóa địa chỉ", Toast.LENGTH_SHORT).show()
                }
                .addOnFailureListener { e ->
                    Toast.makeText(this, "Xóa thất bại: ${e.message}", Toast.LENGTH_LONG).show()
                }
        }

        btnUseLocation.setOnClickListener {
            val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
            if (granted) fetchCurrentLocation()
            else requestLocationPermission.launch(Manifest.permission.ACCESS_FINE_LOCATION)
        }

        btnSaveAddress.setOnClickListener {
            val text = edtAddress.text.toString().trim()
            if (text.isEmpty()) {
                Toast.makeText(this, "Vui lòng nhập địa chỉ", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            btnSaveAddress.isEnabled = false
            Toast.makeText(this, "Đang xác định tọa độ địa chỉ...", Toast.LENGTH_SHORT).show()

            if (lastLat != null && lastLng != null) {
                saveAddress(text, lastLat!!, lastLng!!, btnSaveAddress)
                return@setOnClickListener
            }

            thread {
                val result = WeatherApi.geocodeAddress(text)
                runOnUiThread {
                    if (result == null) {
                        btnSaveAddress.isEnabled = true
                        Toast.makeText(this, "Không tìm thấy địa chỉ. Hãy nhập địa chỉ rõ hơn.", Toast.LENGTH_LONG).show()
                    } else {
                        saveAddress(text, result.first, result.second, btnSaveAddress)
                    }
                }
            }
        }
    }

    private fun loadSavedAddress() {
        db.collection("users").document(userDocId).get()
            .addOnSuccessListener { doc ->
                val addressMap = doc.get("address") as? Map<*, *>
                val text = addressMap?.get("text") as? String ?: ""
                lastLat = (addressMap?.get("lat") as? Number)?.toDouble()
                lastLng = (addressMap?.get("lng") as? Number)?.toDouble()

                if (text.isNotEmpty()) {
                    tvCurrentAddress.text = text
                    edtAddress.setText(text)
                } else {
                    tvCurrentAddress.text = "Chưa cập nhật địa chỉ"
                }
            }
            .addOnFailureListener {
                Toast.makeText(this, "Không thể đọc địa chỉ", Toast.LENGTH_SHORT).show()
            }
    }

    private fun saveAddress(text: String, lat: Double, lng: Double, button: Button) {
        val data = mapOf("address" to mapOf("text" to text, "lat" to lat, "lng" to lng))
        db.collection("users").document(userDocId).set(data, com.google.firebase.firestore.SetOptions.merge())
            .addOnSuccessListener {
                lastLat = lat
                lastLng = lng
                tvCurrentAddress.text = text
                edtAddress.setText(text)
                button.isEnabled = true
                Toast.makeText(this, "Đã lưu địa chỉ", Toast.LENGTH_SHORT).show()
            }
            .addOnFailureListener { e ->
                button.isEnabled = true
                Toast.makeText(this, "Lưu thất bại: ${e.message}", Toast.LENGTH_LONG).show()
            }
    }

    @Suppress("MissingPermission")
    private fun fetchCurrentLocation() {
        val lm = getSystemService(LOCATION_SERVICE) as LocationManager
        val providers = lm.getProviders(true)

        for (provider in providers) {
            val location = lm.getLastKnownLocation(provider) ?: continue
            lastLat = location.latitude
            lastLng = location.longitude
            edtAddress.setText("Vị trí hiện tại")
            Toast.makeText(this, "Đã lấy vị trí hiện tại", Toast.LENGTH_SHORT).show()
            return
        }
        Toast.makeText(this, "Không lấy được vị trí. Hãy bật GPS.", Toast.LENGTH_SHORT).show()
    }
}
