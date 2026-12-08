package com.example.aiot

import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.firebase.auth.EmailAuthProvider
import com.google.firebase.auth.FirebaseAuth

class ProfileActivity : AppCompatActivity() {

    private lateinit var auth: FirebaseAuth

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContentView(R.layout.activity_profile)

        // Firebase Authentication
        auth = FirebaseAuth.getInstance()

        // ==============================
        // ÁNH XẠ VIEW
        // ==============================

        val btnBack =
            findViewById<TextView>(R.id.btnBack)

        val tvProfileName =
            findViewById<TextView>(R.id.tvProfileName)

        val tvProfileEmail =
            findViewById<TextView>(R.id.tvProfileEmail)

        // Ô mật khẩu HIỆN TẠI - cần thêm id này vào activity_profile.xml
        val edtCurrentPassword =
            findViewById<EditText>(R.id.edtCurrentPassword)

        val edtNewPassword =
            findViewById<EditText>(R.id.edtNewPassword)

        val btnChangePassword =
            findViewById<Button>(R.id.btnChangePassword)


        // ==============================
        // NÚT QUAY LẠI
        // ==============================

        btnBack.setOnClickListener {
            finish()
        }


        // ==============================
        // LẤY EMAIL ĐĂNG NHẬP
        // ==============================

        val email =
            auth.currentUser?.email ?: ""


        if (email.isEmpty()) {

            Toast.makeText(
                this,
                "Không tìm thấy tài khoản đăng nhập",
                Toast.LENGTH_SHORT
            ).show()

            finish()
            return
        }


        // ==============================
        // LẤY TÊN TRƯỚC @
        // ==============================

        val username =
            email.substringBefore("@")


        // ==============================
        // HIỂN THỊ THÔNG TIN
        // ==============================

        tvProfileName.text =
            "👤 Tên: $username"

        tvProfileEmail.text =
            "✉️ Gmail: $email"


        // ==============================
        // ĐỔI MẬT KHẨU (có reauthenticate)
        // ==============================

        btnChangePassword.setOnClickListener {

            val currentPassword =
                edtCurrentPassword.text
                    .toString()
                    .trim()

            val newPassword =
                edtNewPassword.text
                    .toString()
                    .trim()

            // Kiểm tra mật khẩu hiện tại đã nhập chưa
            if (currentPassword.isEmpty()) {
                Toast.makeText(
                    this,
                    "Vui lòng nhập mật khẩu hiện tại để xác thực",
                    Toast.LENGTH_SHORT
                ).show()
                return@setOnClickListener
            }

            // Kiểm tra mật khẩu mới
            if (newPassword.length < 6) {

                Toast.makeText(
                    this,
                    "Mật khẩu mới phải có ít nhất 6 ký tự",
                    Toast.LENGTH_SHORT
                ).show()

                return@setOnClickListener
            }


            val user =
                auth.currentUser


            if (user == null) {

                Toast.makeText(
                    this,
                    "Vui lòng đăng nhập lại",
                    Toast.LENGTH_SHORT
                ).show()

                return@setOnClickListener
            }

            btnChangePassword.isEnabled = false

            // ==========================================
            // BƯỚC 1: XÁC THỰC LẠI (reauthenticate)
            // Bắt buộc phải làm bước này trước, nếu không
            // Firebase sẽ báo lỗi:
            // "This operation is sensitive and requires
            //  recent authentication"
            // ==========================================
            val credential =
                EmailAuthProvider.getCredential(email, currentPassword)

            user.reauthenticate(credential)
                .addOnSuccessListener {

                    // ==========================================
                    // BƯỚC 2: SAU KHI XÁC THỰC OK MỚI ĐỔI MẬT KHẨU
                    // ==========================================
                    user.updatePassword(newPassword)
                        .addOnSuccessListener {
                            btnChangePassword.isEnabled = true

                            Toast.makeText(
                                this,
                                "Đổi mật khẩu thành công",
                                Toast.LENGTH_SHORT
                            ).show()

                            edtCurrentPassword.text.clear()
                            edtNewPassword.text.clear()
                        }
                        .addOnFailureListener { error ->
                            btnChangePassword.isEnabled = true

                            Toast.makeText(
                                this,
                                "Đổi mật khẩu thất bại: ${error.message}",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                }
                .addOnFailureListener { error ->
                    btnChangePassword.isEnabled = true

                    // Sai mật khẩu hiện tại sẽ rơi vào đây
                    Toast.makeText(
                        this,
                        "Mật khẩu hiện tại không đúng: ${error.message}",
                        Toast.LENGTH_LONG
                    ).show()
                }
        }
    }
}
