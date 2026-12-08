package com.example.aiot

import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.firebase.firestore.FirebaseFirestore

class DiseaseEditActivity : AppCompatActivity() {

    private val db = FirebaseFirestore.getInstance()
    private var diseaseId: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_disease_edit)

        diseaseId = intent.getStringExtra("DISEASE_ID")

        val btnBack = findViewById<TextView>(R.id.btnBack)
        val tvTitle = findViewById<TextView>(R.id.tvEditTitle)
        val edtName = findViewById<EditText>(R.id.edtDiseaseName)
        val edtSymptom = findViewById<EditText>(R.id.edtDiseaseSymptom)
        val edtTreatment = findViewById<EditText>(R.id.edtDiseaseTreatment)
        val btnSave = findViewById<Button>(R.id.btnSaveDisease)
        val btnDelete = findViewById<Button>(R.id.btnDeleteDisease)

        btnBack.setOnClickListener { finish() }

        if (diseaseId.isNullOrEmpty()) {
            tvTitle.text = "THÊM BỆNH MỚI"
            btnDelete.visibility = View.GONE
        } else {
            tvTitle.text = "CHỈNH SỬA BỆNH"
            btnDelete.visibility = View.VISIBLE
            db.collection("diseases").document(diseaseId!!).get()
                .addOnSuccessListener { doc ->
                    edtName.setText(doc.getString("name") ?: "")
                    edtSymptom.setText(doc.getString("symptom") ?: "")
                    edtTreatment.setText(doc.getString("treatment") ?: "")
                }
        }

        btnSave.setOnClickListener {
            val name = edtName.text.toString().trim()
            val symptom = edtSymptom.text.toString().trim()
            val treatment = edtTreatment.text.toString().trim()

            if (name.isEmpty() || symptom.isEmpty() || treatment.isEmpty()) {
                Toast.makeText(this, "Vui lòng điền đủ Tên bệnh, Dấu hiệu, Cách xử lý", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            val data = mapOf("name" to name, "symptom" to symptom, "treatment" to treatment)
            val diseasesRef = db.collection("diseases")
            val docRef = if (diseaseId != null) diseasesRef.document(diseaseId!!) else diseasesRef.document()

            docRef.set(data).addOnSuccessListener {
                Toast.makeText(this, "Đã lưu thông tin bệnh", Toast.LENGTH_SHORT).show()
                finish()
            }.addOnFailureListener { e ->
                Toast.makeText(this, "Lưu thất bại: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }

        btnDelete.setOnClickListener {
            diseaseId?.let { id ->
                db.collection("diseases").document(id).delete().addOnSuccessListener {
                    Toast.makeText(this, "Đã xoá bệnh", Toast.LENGTH_SHORT).show()
                    finish()
                }
            }
        }
    }
}
