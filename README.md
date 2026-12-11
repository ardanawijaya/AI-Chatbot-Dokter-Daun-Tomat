# Dokter Daun Tomat

Chatbot AI berbasis **agentic architecture** untuk mendeteksi penyakit daun tomat dan memberi rekomendasi budidaya. Pengguna dapat mengunggah foto daun, bertanya dalam bahasa Indonesia, dan mendapat jawaban yang didukung model klasifikasi gambar, basis pengetahuan, serta data cuaca.

Proyek ini dibuat untuk **Capstone Project Data Science & Generative AI** (CELERATES, Studi Independen, periode 26 Nov – 18 Des 2026).

**Demo:** `https://ai-chatbot-dokter-daun-tomat.streamlit.app/`

---

## Fitur

- **Klasifikasi penyakit daun tomat** dari foto (10 kelas, termasuk daun sehat).
- **Tanya jawab** seputar gejala, penyebab, dan penanganan penyakit berdasarkan basis pengetahuan (RAG).
- **Info cuaca** untuk membantu keputusan budidaya (Open-Meteo).
- Menampilkan **tingkat keyakinan**, 3 kandidat teratas, tool yang dipakai agent, dan tautan sumber.
- Tab **Tentang Data & Model** berisi EDA, perbandingan eksperimen model, dan hasil evaluasi.

## Arsitektur

```
User (teks / foto daun)
        │
   Streamlit UI (app.py)
        │
   Agent (LangGraph ReAct) ── LLM: Google Gemini
        ├─ Tool 1: classify_disease  → CNN EfficientNetB0 (.keras)
        ├─ Tool 2: consult_knowledge → RAG (TF-IDF, knowledge_base_tomat.json)
        └─ Tool 3: get_weather       → Open-Meteo API
```

## Model

| Item | Keterangan |
|---|---|
| Dataset | PlantVillage (daun tomat, 10 kelas), split stratified 70/15/15 |
| Eksperimen | 3 arsitektur (Custom CNN, MobileNetV2, EfficientNetB0) × dengan/tanpa class weight |
| Model terpilih | **EfficientNetB0 dengan class weight** |
| Val F1 macro | 0,9137 |
| Test accuracy | 92,14% |
| Test F1 macro | 90,49% |

Class weight dipakai untuk mengimbangi jumlah foto yang tidak sama antar kelas, agar model tidak hanya pandai pada kelas yang datanya banyak.

## Struktur Repo

```
.
├── app.py                      # Aplikasi Streamlit
├── agent_core.py               # Agent LangGraph + 3 tool
├── rag_engine.py               # Mesin RAG (TF-IDF)
├── knowledge_base_tomat.json   # Basis pengetahuan penyakit tomat
├── class_names.json            # Label kelas CNN
├── models/
│   └── EfficientNetB0_With_Class_Weight.keras
├── assets/                     # Grafik EDA & evaluasi
├── .streamlit/
│   └── secrets.toml.example    # Contoh konfigurasi API key
└── requirements.txt
```

## Menjalankan Secara Lokal

Dibutuhkan **Python 3.12** (TensorFlow belum mendukung Python 3.14).

```bash
# 1. Buat dan aktifkan virtual environment
py -3.12 -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 2. Pasang library
pip install -r requirements.txt

# 3. Isi API key
#    Buat file .streamlit/secrets.toml dengan isi:
#    GEMINI_API_KEY = "kunci_api_kamu"

# 4. Jalankan
streamlit run app.py
```

## Deploy ke Streamlit Cloud

1. Push repo ke GitHub (**jangan** sertakan `.streamlit/secrets.toml`).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repo, branch, dan file `app.py`.
3. Di **Advanced settings**, pilih **Python 3.12** dan isi **Secrets**:
   ```toml
   GEMINI_API_KEY = "kunci_api_kamu"
   ```
4. Klik **Deploy**.

## Teknologi

Python · Streamlit · TensorFlow/Keras · scikit-learn · LangChain · LangGraph · Google Gemini · Open-Meteo

## Keterbatasan

- PlantVillage berisi foto terkontrol (latar bersih), sehingga akurasi pada foto lapangan bisa lebih rendah.
- Model hanya mengenali 10 kelas daun tomat.
- Hasil berupa perkiraan, **bukan diagnosis pakar**. Untuk penggunaan pestisida, ikuti label produk terdaftar dan konsultasikan dengan penyuluh pertanian.
- Penggunaan Gemini free tier dibatasi kuota request per menit.

## Tim

| Nama | NIM | Peran |
|---|---|---|
| Rabbani Nabil Musyaffa | 24051214097 | Data & EDA |
| Helmalia Arnanta Eka Putri | 24051214050 | Modeling CNN |
| Muhamad Safa Al Kafi | 24051214191 | RAG & Knowledge Base |
| Yuwanda Aji Pangestu | 24051214108 | Agent & Tools |
| Dwika Wijaya Ardana | 24051214161 | Streamlit & Deployment |

## Sumber Data

- PlantVillage Dataset (Kaggle)
- Dokumen basis pengetahuan: lihat tautan sumber di `knowledge_base_tomat.json`
- Data cuaca: [Open-Meteo](https://open-meteo.com)
