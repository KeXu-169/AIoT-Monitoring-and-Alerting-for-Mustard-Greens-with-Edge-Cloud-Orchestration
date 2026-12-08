package com.example.aiot

import android.content.Intent
import android.os.Bundle
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.google.firebase.firestore.FirebaseFirestore

/**
 * Man hinh Thong tin ve benh - dung Firestore collection "diseases".
 */
class DiseaseListActivity : AppCompatActivity() {

    private val db = FirebaseFirestore.getInstance()
    private val diseaseList = ArrayList<Disease>()
    private lateinit var adapter: DiseaseAdapter

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_disease_list)

        val btnBack = findViewById<TextView>(R.id.btnBack)
        val rv = findViewById<RecyclerView>(R.id.rvDiseases)
        val fab = findViewById<FloatingActionButton>(R.id.fabAddDisease)

        btnBack.setOnClickListener { finish() }

        rv.layoutManager = LinearLayoutManager(this)
        adapter = DiseaseAdapter(diseaseList) { disease ->
            val intent = Intent(this, DiseaseEditActivity::class.java)
            intent.putExtra("DISEASE_ID", disease.id)
            startActivity(intent)
        }
        rv.adapter = adapter

        fab.setOnClickListener {
            startActivity(Intent(this, DiseaseEditActivity::class.java))
        }

        db.collection("diseases").addSnapshotListener { snapshot, _ ->
            if (snapshot == null) return@addSnapshotListener
            diseaseList.clear()
            for (doc in snapshot.documents) {
                val disease = Disease(
                    id = doc.id,
                    name = doc.getString("name") ?: "",
                    symptom = doc.getString("symptom") ?: "",
                    treatment = doc.getString("treatment") ?: "",
                )
                diseaseList.add(disease)
            }
            adapter.notifyDataSetChanged()
        }
    }
}
