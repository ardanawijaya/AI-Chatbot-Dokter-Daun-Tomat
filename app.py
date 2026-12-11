"""Streamlit app — Dokter Daun Tomat: AI Deteksi & Konsultasi Penyakit Daun Tomat (CELERATES Capstone)."""
from __future__ import annotations

import base64
import html
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
ASSETS = BASE / "assets"

# --- konfigurasi path & API key SEBELUM agent_core diimpor (modul membaca env saat import)
os.environ.setdefault("RAG_DIR", str(BASE))
os.environ.setdefault("CLASS_NAMES_PATH", str(BASE / "class_names.json"))
os.environ.setdefault("CNN_MODEL_PATH", str(BASE / "models" / "EfficientNetB0_With_Class_Weight.keras"))
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    os.environ["GOOGLE_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass


def _find_logo() -> Path | None:
    """Cari file logo di folder assets (dukung berbagai ekstensi gambar)."""
    for name in ("logo.png", "logo.jpg", "logo.jpeg", "logo.webp"):
        p = ASSETS / name
        if p.is_file():
            return p
    return None


LOGO_PATH = _find_logo()
st.set_page_config(
    page_title="Dokter Daun Tomat",
    page_icon=str(LOGO_PATH) if LOGO_PATH else "🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Data & Konfigurasi Konten
NAV_ITEMS = [
    ("chat", "💬 Chatbot"),
    ("about", "📊 Tentang Data & Model"),
    ("team", "👥 Tentang Aplikasi & Kelompok"),
]

CONTOH = [
    ("🌿", "Apa gejala dan penyebab early blight pada tomat?"),
    ("🦠", "Bagaimana mencegah virus kuning keriting?"),
    ("⛅", "Cuaca di Kediri minggu ini aman nggak buat tomat?"),
]

QUICK_CHIPS = [
    ("🔍 Deteksi Early Blight", "Bagaimana cara mendeteksi dan mengenali gejala early blight pada daun tomat?"),
    ("🌱 Pencegahan Virus Kuning", "Bagaimana langkah pencegahan virus kuning keriting (TYLCV) pada tanaman tomat?"),
    ("⛅ Cek Cuaca Kediri", "Bagaimana kondisi cuaca di Kediri minggu ini dan risikonya bagi tanaman tomat?"),
    ("🧪 Rekomendasi Pestisida", "Apa panduan penanganan dan penggunaan pestisida yang aman untuk penyakit daun tomat?"),
]

# Informasi kelompok (nama, NIM, peran, dan tugas masing-masing anggota)
TEAM_INFO = {
    "nama_kelompok": "Kelompok Capstone Dokter Daun Tomat",
    "program": "Studi Independen CELERATES (Data Science & Generative AI)",
    "deskripsi_singkat": (
        "Kami mengembangkan asisten AI multimodal untuk membantu petani dan pemula mendiagnosis "
        "penyakit daun tomat dari foto, menelusuri pengetahuan agronomi terverifikasi, serta memantau "
        "risiko cuaca lokal secara interaktif."
    ),
    "github_url": "https://github.com/ardanawijaya/AI-Chatbot-Dokter-Daun-Tomat.git",  # Isi URL repository GitHub di sini nanti jika sudah tersedia
    "anggota": [
        {
            "nama": "Rabbani Nabil Musyaffa",
            "nim": "24051214097",
            "peran": "Data & EDA",
            "tugas": (
                "Memilih komoditas tomat, mengunduh dan merapikan dataset gambar PlantVillage, "
                "preprocessing (resize 224×224, augmentasi, split train/val/test 70/15/15), serta EDA "
                "(distribusi kelas, contoh gambar, dan analisis ketidakseimbangan data)."
            ),
            "badge": "1. Data & EDA",
        },
        {
            "nama": "Helmalia Arnanta Eka Putri",
            "nim": "24051214050",
            "peran": "Modeling CNN",
            "tugas": (
                "Eksperimen 3 arsitektur model (Custom CNN, MobileNetV2, EfficientNetB0) dengan/tanpa class weight, "
                "membandingkan akurasi, F1 macro, confusion matrix, dan jumlah parameter, lalu mengekspor model terbaik."
            ),
            "badge": "2. Modeling CNN",
        },
        {
            "nama": "Muhamad Safa Al Kafi",
            "nim": "24051214191",
            "peran": "RAG & Knowledge Base",
            "tugas": (
                "Mengumpulkan dokumen budidaya dan penyakit tomat dari sumber terpercaya, chunking, "
                "membangun retrieval TF-IDF dan tool pencarian pengetahuan, serta menguji kualitas jawaban."
            ),
            "badge": "3. RAG & Knowledge Base",
        },
        {
            "nama": "Yuwanda Aji Pangestu",
            "nim": "24051214108",
            "peran": "Agent & Tools",
            "tugas": (
                "Membangun AI agent LangGraph + Gemini, merangkai tool classify_disease (membungkus model CNN), "
                "consult_knowledge, dan get_weather (Open-Meteo), serta merancang system prompt dan penanganan error."
            ),
            "badge": "4. Agent & Tools",
        },
        {
            "nama": "Dwika Wijaya Ardana",
            "nim": "24051214161",
            "peran": "Streamlit & Deployment",
            "tugas": (
                "Merancang UI/UX aplikasi Streamlit (unggah foto, chat, riwayat, tab data & model), "
                "mengintegrasikan agent ke antarmuka, mengelola requirements.txt & st.secrets, serta deployment dan uji performa."
            ),
            "badge": "5. Streamlit & Deployment",
        },
    ],
}

APP_PIPELINE = [
    ("📷", "1. Klasifikasi Visual CNN", "Model EfficientNetB0 menganalisis foto daun tomat (224×224 px) ke dalam 10 kelas kondisi daun beserta skor keyakinan."),
    ("📚", "2. RAG Knowledge Base", "Mesin retrieval lokal mencari gejala, penyebab, pencegahan, dan saran penanganan dari basis pengetahuan terkurasi."),
    ("🌦️", "3. Analisis Cuaca Real-Time", "Integrasi Open-Meteo API mengecek suhu, kelembapan, dan prakiraan hujan 7 hari untuk menilai risiko infeksi jamur."),
    ("🤖", "4. Orkestrasi AI Agent", "Agent Gemini menggabungkan hasil CNN, RAG, dan cuaca menjadi jawaban praktis berbahasa Indonesia yang mudah dipahami."),
]

EXPERIMENT_ROWS = [
    ["EfficientNetB0", "Ya", 0.9273, 0.9199, 0.9123, 0.9137, 4_214_829],
    ["EfficientNetB0", "Tidak", 0.9265, 0.9125, 0.9040, 0.9036, 4_214_829],
    ["MobileNetV2", "Tidak", 0.9012, 0.8874, 0.8745, 0.8783, 2_423_242],
    ["Custom_CNN", "Ya", 0.8894, 0.8785, 0.8800, 0.8723, 424_522],
    ["MobileNetV2", "Ya", 0.8883, 0.8556, 0.8746, 0.8623, 2_423_242],
    ["Custom_CNN", "Tidak", 0.8024, 0.8051, 0.7511, 0.7608, 424_522],
]

TEST_METRICS = [
    ("Accuracy", "92,14%", "Data uji"),
    ("Precision Macro", "91,39%", "10 kelas"),
    ("Recall Macro", "90,17%", "10 kelas"),
    ("F1 Macro", "90,49%", "Model terbaik"),
]

# SVG data URI untuk ikon kamera + daun di dalam kotak unggah foto
CAMERA_LEAF_SVG_URI = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 24 24' fill='none'>"
    "<path d='M4 7.5A2.5 2.5 0 0 1 6.5 5h1.6l1.1-1.5h5.6L15.9 5h1.6A2.5 2.5 0 0 1 20 7.5v9A2.5 2.5 0 0 1 17.5 19h-11A2.5 2.5 0 0 1 4 16.5v-9Z' stroke='%2394a3b8' stroke-width='1.7'/>"
    "<circle cx='11.2' cy='12' r='3' stroke='%2394a3b8' stroke-width='1.7'/>"
    "<path d='M15.5 18.5c3.5 0 5.5-2.5 5.5-6.5-3.5 0-5.5 2-5.5 6.5Z' fill='%2322c55e'/>"
    "</svg>"
)


def _img_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def inject_custom_css():
    st.markdown(
        f"""
<style>
/* --- Global Dark Canvas & Layout --- */
.stApp {{
    background: radial-gradient(circle at 75% 18%, rgba(229, 72, 77, 0.06), transparent 45%),
                radial-gradient(circle at 20% 80%, rgba(34, 197, 94, 0.05), transparent 45%),
                #0b0f17;
    color: #f1f5f9;
}}

.block-container {{
    padding-top: 3.3rem !important;
    padding-bottom: 1.5rem !important;
    max-width: 1180px;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
}}

/* --- Sidebar Styling --- */
section[data-testid="stSidebar"] {{
    background-color: #111622 !important;
    border-right: 1px solid #1e293b;
}}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    padding-top: 1.15rem !important;
    padding-bottom: 1rem !important;
    min-height: 100vh !important;
    display: flex !important;
    flex-direction: column !important;
}}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {{
    min-height: calc(100vh - 2.5rem) !important;
    display: flex !important;
    flex-direction: column !important;
}}

.st-key-sidebar_examples {{
    margin-top: auto !important;
    margin-bottom: auto !important;
    padding: 0.6rem 0;
}}

.st-key-sidebar_footer {{
    margin-top: auto !important;
}}

.sidebar-logo-wrap {{
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 0.35rem 0.25rem 0.85rem 0.25rem;
}}

.sidebar-logo-wrap img {{
    max-width: 195px;
    width: 100%;
    height: auto;
    object-fit: contain;
    margin-bottom: 0.45rem;
    filter: drop-shadow(0 6px 14px rgba(0, 0, 0, 0.45));
}}

.sidebar-subtitle {{
    font-size: 0.76rem;
    line-height: 1.35;
    color: #94a3b8;
    margin: 0;
}}

.sidebar-section-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #64748b;
    text-transform: uppercase;
    margin: 1.1rem 0 0.5rem 0;
}}

section[data-testid="stSidebar"] button[kind="primary"] {{
    background: linear-gradient(#131b29, #131b29) padding-box,
                linear-gradient(90deg, #22c55e, #e5484d) border-box !important;
    border: 1.5px solid transparent !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
    padding: 0.55rem 0.9rem !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
}}

section[data-testid="stSidebar"] button[kind="primary"]:hover {{
    transform: translateY(-1px);
    box-shadow: 0 4px 18px rgba(229, 72, 77, 0.22);
}}

section[data-testid="stSidebar"] button[kind="secondary"] {{
    background-color: #161d2b !important;
    border: 1px solid #243044 !important;
    border-radius: 10px !important;
    color: #cbd5e1 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: 0.83rem !important;
    line-height: 1.35 !important;
    padding: 0.65rem 0.8rem !important;
    min-height: 3.1rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}}

section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
    background-color: #1c2536 !important;
    border-color: #3b4d6b !important;
    color: #f8fafc !important;
}}

section[data-testid="stSidebar"] button[kind="secondary"] p {{
    text-align: left !important;
    font-size: 0.83rem !important;
}}

.agent-info-card {{
    background-color: #141b29;
    border: 1px solid #222e42;
    border-radius: 12px;
    padding: 0.9rem 0.95rem;
    margin-top: 1rem;
}}

.agent-info-title {{
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #64748b;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}}

.agent-info-heading {{
    font-size: 0.85rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 0.4rem;
}}

.agent-info-list {{
    margin: 0;
    padding-left: 1.05rem;
    font-size: 0.79rem;
    line-height: 1.5;
    color: #94a3b8;
}}

.agent-info-disclaimer {{
    margin-top: 0.7rem;
    padding-top: 0.6rem;
    border-top: 1px solid #1f293b;
    font-size: 0.75rem;
    line-height: 1.4;
    color: #64748b;
}}

/* --- Top Navigation Bar & Status Pill --- */
.st-key-top_header_bar {{
    border-bottom: 1px solid #1e293b;
    padding-bottom: 0.75rem;
    margin-bottom: 0.9rem;
}}

.st-key-top_header_bar [data-testid="stElementContainer"],
.st-key-top_header_bar [data-testid="stMarkdownContainer"],
.st-key-top_header_bar [data-testid="stMarkdownContainer"] p,
.st-key-top_header_bar [data-testid="stButton"] {{
    margin: 0 !important;
    padding: 0 !important;
}}

div[class*="st-key-nav_"] button {{
    background-color: #131a27 !important;
    border: 1px solid #222e42 !important;
    border-radius: 10px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 0.85rem !important;
    color: #94a3b8 !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
    transition: all 0.16s ease !important;
}}

div[class*="st-key-nav_"] button p {{
    white-space: nowrap !important;
    font-size: 0.86rem !important;
    margin: 0 !important;
}}

div[class*="st-key-nav_"] button:hover {{
    color: #f8fafc !important;
    background-color: #192233 !important;
    border-color: #364763 !important;
}}

div[class*="st-key-nav_"] button[kind="primary"] {{
    color: #ffffff !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, rgba(229, 72, 77, 0.18), rgba(229, 72, 77, 0.08)) !important;
    border: 1px solid #e5484d !important;
    box-shadow: 0 0 14px rgba(229, 72, 77, 0.16) !important;
}}

.top-status-row {{
    display: flex;
    justify-content: flex-end;
    align-items: center;
    height: 38px;
}}

.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    height: 38px;
    padding: 0 0.9rem;
    border-radius: 10px;
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(20, 29, 43, 0.95);
    border: 1px solid #223047;
    white-space: nowrap;
}}

.status-pill.active {{
    color: #4ade80;
    border-color: rgba(34, 197, 94, 0.35);
}}

.status-pill.warn {{
    color: #fbbf24;
    border-color: rgba(251, 191, 36, 0.35);
}}

.status-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}}

.status-dot.green {{
    background: #22c55e;
    box-shadow: 0 0 8px #22c55e;
}}

.status-dot.amber {{
    background: #f59e0b;
}}

/* --- Hero Welcome Section --- */
.hero-wrap {{
    text-align: center;
    padding: 0.8rem 1rem 0.65rem 1rem;
    max-width: 760px;
    margin: 0 auto;
}}

.hero-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #161d2b;
    border: 1px solid #263248;
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: #cbd5e1;
    margin-bottom: 0.85rem;
}}

.hero-badge-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #e5484d;
    display: inline-block;
}}

.hero-title {{
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 0 0 0.4rem 0;
}}

.hero-subtitle {{
    font-size: 0.98rem;
    color: #94a3b8;
    margin: 0 auto 1rem auto;
    line-height: 1.5;
}}

/* --- Centered Dropzone Card Matching Mockup --- */
.upload-outer-shell {{
    background: #111622;
    border: 1px solid #222d40;
    border-radius: 18px;
    padding: 0.9rem;
    max-width: 760px;
    margin: 0 auto;
}}

[data-testid="stFileUploader"] {{
    max-width: 760px;
    margin: 0 auto;
}}

[data-testid="stFileUploader"] > label {{
    display: none !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    gap: 0.85rem !important;
    min-height: 240px !important;
    padding: 2rem 1.5rem !important;
    background-color: #141a26 !important;
    border: 1.5px dashed #2e3b52 !important;
    border-radius: 14px !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: #22c55e !important;
    background-color: #171f2e !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] {{
    order: 1 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    text-align: center !important;
    gap: 0.5rem !important;
    margin: 0 !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"]::before {{
    content: "";
    width: 56px;
    height: 56px;
    border-radius: 14px;
    background-color: #1e2736;
    border: 1px solid #2f3c54;
    background-image: url("{CAMERA_LEAF_SVG_URI}");
    background-repeat: no-repeat;
    background-position: center;
    background-size: 30px 30px;
    display: block;
    margin-bottom: 0.3rem;
}}

[data-testid="stFileUploaderDropzoneInstructions"] > div {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    gap: 0.25rem !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] > div::before {{
    content: "Unggah Foto Daun Tomat (Opsional)";
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
}}

[data-testid="stFileUploaderDropzoneInstructions"] > div::after {{
    content: "Seret dan lepas foto daun tomat di sini, atau klik tombol di bawah untuk memilih file";
    font-size: 0.86rem;
    color: #94a3b8;
    order: 2;
}}

[data-testid="stFileUploaderDropzoneInstructions"] > div > span {{
    font-size: 0 !important;
    order: 3;
    margin-top: 0.45rem;
    overflow: visible !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] > div > span::before {{
    content: "Mendukung JPG, PNG • Maksimal 200MB";
    font-size: 0.76rem;
    color: #cbd5e1;
    background: #1b2333;
    border: 1px solid #2b374d;
    border-radius: 8px;
    padding: 0.28rem 0.75rem;
    display: inline-block;
}}

[data-testid="stFileUploaderDropzone"] button {{
    order: 2 !important;
    background: #1c2434 !important;
    border: 1px solid #32405a !important;
    color: #e2e8f0 !important;
    border-radius: 9px !important;
    padding: 0.42rem 1.1rem !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
}}

[data-testid="stFileUploaderDropzone"] button:hover {{
    border-color: #22c55e !important;
    color: #ffffff !important;
}}

/* --- Quick Action Chips (No Truncation) --- */
div[class*="st-key-chip_"] button {{
    background-color: #141b29 !important;
    border: 1px solid #263349 !important;
    border-radius: 999px !important;
    color: #e2e8f0 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.42rem 0.65rem !important;
    white-space: nowrap !important;
    transition: all 0.18s ease !important;
}}

div[class*="st-key-chip_"] button p {{
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: unset !important;
    font-size: 0.8rem !important;
}}

div[class*="st-key-chip_"] button:hover {{
    background-color: #1b2538 !important;
    border-color: #22c55e !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}}

/* --- Sticky Bottom Chat Input --- */
[data-testid="stBottom"] {{
    background: linear-gradient(180deg, rgba(11, 15, 23, 0) 0%, #0b0f17 28%) !important;
    padding-top: 0.75rem !important;
}}

[data-testid="stChatInput"] > div {{
    background-color: #141a26 !important;
    border: 1px solid #2a364c !important;
    border-radius: 14px !important;
}}

[data-testid="stChatInputSubmitButton"] {{
    background-color: #e5484d !important;
    color: #ffffff !important;
    border-radius: 9px !important;
}}

/* --- Chat Messages & Meta Cards --- */
div[data-testid="stChatMessage"] {{
    background-color: #121825;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.65rem;
}}

.tool-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.5rem 0 0.35rem 0;
}}

.tool-pill {{
    font-size: 0.75rem;
    color: #93c5fd;
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
}}

/* --- Uniform Cards for Tab 2 & Tab 3 --- */
.ui-card {{
    background: #121825;
    border: 1px solid #222d40;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}}

.ui-card-sm {{
    background: #131a27;
    border: 1px solid #222e42;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    height: 100%;
}}

.section-pill {{
    display: inline-block;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #4ade80;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.25);
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    margin-bottom: 0.45rem;
}}

.section-heading {{
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.3rem 0;
}}

.section-desc {{
    font-size: 0.9rem;
    color: #94a3b8;
    line-height: 1.55;
    margin-bottom: 0.8rem;
}}

.metric-tile {{
    background: linear-gradient(180deg, #161f2f 0%, #111724 100%);
    border: 1px solid #243147;
    border-radius: 12px;
    padding: 0.9rem 1rem;
}}

.metric-tile-label {{
    font-size: 0.78rem;
    color: #94a3b8;
    margin-bottom: 0.2rem;
}}

.metric-tile-value {{
    font-size: 1.6rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}}

.metric-tile-sub {{
    font-size: 0.75rem;
    color: #4ade80;
    margin-top: 0.2rem;
}}

.member-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    align-items: stretch;
}}

.member-card {{
    background: #131a27;
    border: 1px solid #243147;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    display: flex;
    flex-direction: column;
    transition: border-color 0.2s ease;
}}

.member-card-center {{
    grid-column: 1 / -1;
    width: calc(50% - 0.5rem);
    justify-self: center;
}}

@media (max-width: 768px) {{
    .member-grid {{
        grid-template-columns: 1fr;
    }}
    .member-card-center {{
        width: 100%;
    }}
}}

.member-card:hover {{
    border-color: #38bdf8;
}}

.member-badge {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    color: #fca5a5;
    background: rgba(229, 72, 77, 0.14);
    border: 1px solid rgba(229, 72, 77, 0.3);
    border-radius: 999px;
    padding: 0.16rem 0.6rem;
    margin-bottom: 0.5rem;
}}

.member-name {{
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.15rem 0;
}}

.member-role {{
    font-size: 0.84rem;
    font-weight: 600;
    color: #4ade80;
    margin: 0 0 0.5rem 0;
}}

.member-task {{
    font-size: 0.84rem;
    color: #94a3b8;
    line-height: 1.5;
    margin: 0;
}}

.pipeline-icon {{
    font-size: 1.4rem;
    margin-bottom: 0.35rem;
}}

.pipeline-title {{
    font-size: 0.95rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.25rem;
}}

.pipeline-desc {{
    font-size: 0.83rem;
    color: #94a3b8;
    line-height: 1.48;
    margin: 0;
}}
</style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model dan agent…")
def load_agent():
    import agent_core as ac
    ac._load_model()  # muat CNN sekali di awal
    return ac, ac.build_agent()


def init_state():
    ss = st.session_state
    ss.setdefault("active_tab", "chat")
    ss.setdefault("messages", [])
    ss.setdefault("session", {})
    ss.setdefault("thread_id", None)
    ss.setdefault("sent_file", None)
    ss.setdefault("pending", None)


def reset_chat():
    for k in ("messages", "session", "thread_id", "sent_file", "pending"):
        st.session_state.pop(k, None)
    st.session_state["active_tab"] = "chat"
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


def render_sidebar():
    with st.sidebar:
        if LOGO_PATH:
            uri = _img_data_uri(LOGO_PATH)
            st.markdown(
                f"""
<div class="sidebar-logo-wrap">
  <img src="{uri}" alt="Logo Dokter Daun Tomat" />
  <p class="sidebar-subtitle">CELERATES Data Science &amp; Generative AI</p>
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### 🍅 Dokter Daun Tomat")
            st.caption("CELERATES Data Science & Generative AI")

        st.button(
            "＋ Percakapan Baru",
            key="new_chat_btn",
            type="primary",
            on_click=reset_chat,
            width="stretch",
        )

        with st.container(key="sidebar_examples"):
            st.markdown('<div class="sidebar-section-label">Contoh Pertanyaan</div>', unsafe_allow_html=True)
            for i, (icon, q) in enumerate(CONTOH):
                if st.button(f"{icon}  {q}", key=f"ex{i}", type="secondary", width="stretch"):
                    st.session_state.active_tab = "chat"
                    st.session_state.pending = q

        with st.container(key="sidebar_footer"):
            st.markdown(
                """
<div class="agent-info-card">
  <div class="agent-info-title">Informasi Agen &amp; Tools</div>
  <div class="agent-info-heading">Agent: Gemini + 3 Tools</div>
  <ul class="agent-info-list">
    <li>Klasifikasi CNN (Penyakit Daun)</li>
    <li>RAG Knowledge Base (Pestisida &amp; Gejala)</li>
    <li>Cuaca Open-Meteo</li>
  </ul>
  <div class="agent-info-disclaimer">
    Untuk pestisida, ikuti label resmi &amp; konsultasikan ke penyuluh pertanian.
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )


def render_top_nav(model_ok: bool, key_ok: bool):
    ss = st.session_state
    with st.container(key="top_header_bar"):
        c1, c2, c3, _, status_col = st.columns([0.95, 1.55, 1.9, 0.9, 1.45], vertical_alignment="center")
        for col, (tab_id, label) in zip((c1, c2, c3), NAV_ITEMS):
            with col:
                is_active = ss.active_tab == tab_id
                if st.button(
                    label,
                    key=f"nav_{tab_id}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    ss.active_tab = tab_id
                    st.rerun()
        with status_col:
            if model_ok and key_ok:
                pill = '<div class="status-pill active"><span class="status-dot green"></span> Gemini Agent Active</div>'
            else:
                pill = '<div class="status-pill warn"><span class="status-dot amber"></span> Perlu Konfigurasi</div>'
            st.markdown(f'<div class="top-status-row">{pill}</div>', unsafe_allow_html=True)


def render_meta(msg):
    pred = msg.get("prediction")
    if pred:
        info = msg["info"]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(
                f"""
<div class="metric-tile">
  <div class="metric-tile-label">Perkiraan Penyakit</div>
  <div class="metric-tile-value" style="font-size:1.15rem;">{html.escape(info['nama'])}</div>
  <div class="metric-tile-sub">{pred['confidence']:.1%} yakin</div>
</div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.caption("3 kandidat teratas")
            for k in pred["top_k"]:
                st.progress(
                    min(k["confidence"], 1.0),
                    text=f"{info['indo'].get(k['label'], k['label'])} — {k['confidence']:.1%}",
                )
        if pred["confidence"] < 0.55:
            st.warning("Keyakinan model rendah. Coba foto ulang dengan daun lebih jelas dan cahaya cukup.")
    if msg.get("tools"):
        pills = "".join(f'<span class="tool-pill">🔧 {html.escape(t)}</span>' for t in msg["tools"])
        st.markdown(f'<div class="tool-pills">{pills}</div>', unsafe_allow_html=True)
    for s in msg.get("sources", []):
        st.markdown(f"- 📚 [{s}]({s})")


def _save_temp_upload(uploaded_file) -> tuple[str, bytes]:
    img_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(img_bytes)
        return f.name, img_bytes


def tab_chat():
    ac, agent = load_agent()
    ss = st.session_state
    indo = ac._class_info()["nama_indonesia"]

    hero_slot = st.empty()
    chat_box = st.container()

    up = None
    if len(ss.messages) == 0:
        with hero_slot.container():
            st.markdown(
                """
<div class="hero-wrap">
  <div class="hero-badge"><span class="hero-badge-dot"></span> AI Diagnostik &amp; Konsultasi Tanaman</div>
  <h1 class="hero-title">Halo, Petani Tomat!</h1>
  <p class="hero-subtitle">
    Diagnosis penyakit daun tomat menggunakan AI atau tanyakan perawatan tanaman Anda secara langsung.
  </p>
</div>
                """,
                unsafe_allow_html=True,
            )

            _, center_col, _ = st.columns([0.4, 4.8, 0.4])
            with center_col:
                up = st.file_uploader(
                    "Unggah Foto Daun Tomat (Opsional)",
                    type=["jpg", "jpeg", "png"],
                    key=f"up{ss.get('uploader_key', 0)}",
                )
                if up:
                    c_img, c_act = st.columns([1.1, 2.4], vertical_alignment="center")
                    c_img.image(up, width=170, caption="Foto siap dianalisis")
                    with c_act:
                        st.info("Foto siap dikirim. Ketik pertanyaan di kolom bawah atau klik tombol analisis langsung.")
                        if st.button("🚀 Analisis Foto Ini Sekarang", key="analyze_up_btn", type="primary"):
                            ss.pending = "Tolong identifikasi penyakit pada foto daun tomat ini, jelaskan gejala, penyebab, dan saran penanganannya."

                st.write("")
                chip_cols = st.columns([1.05, 1.25, 0.95, 1.15])
                for idx, (label, chip_prompt) in enumerate(QUICK_CHIPS):
                    with chip_cols[idx]:
                        if st.button(label, key=f"chip_{idx}", width="stretch"):
                            ss.pending = chip_prompt

    with chat_box:
        for m in ss.messages:
            with st.chat_message(m["role"]):
                if m.get("image"):
                    st.image(m["image"], width=220)
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    render_meta(m)

    # st.chat_input berada di level utama (bukan dalam st.tabs/st.columns) agar selalu menempel di bawah
    chat_val = st.chat_input(
        "Tanyakan soal penyakit daun tomat…",
        accept_file=True,
        file_type=["jpg", "jpeg", "png"],
        key="main_chat_input",
    )

    pending = ss.pop("pending", None)
    prompt = None
    attached_from_input = None

    if chat_val:
        if isinstance(chat_val, str):
            prompt = chat_val.strip()
        else:
            prompt = (chat_val.text or "").strip()
            if chat_val.files:
                attached_from_input = chat_val.files[0]
                if not prompt:
                    prompt = "Tolong identifikasi penyakit pada foto daun tomat ini, jelaskan gejala, penyebab, dan saran penanganannya."
    elif pending:
        prompt = pending

    if not prompt:
        return

    img_path, img_bytes = None, None
    if attached_from_input is not None:
        img_path, img_bytes = _save_temp_upload(attached_from_input)
    elif up is not None and ss.sent_file != (up.name, up.size):
        img_path, img_bytes = _save_temp_upload(up)
        ss.sent_file = (up.name, up.size)

    # Hilangkan tampilan hero awal begitu percakapan dimulai sehingga jawaban berada di atas form chat
    hero_slot.empty()

    ss.messages.append({"role": "user", "content": prompt, "image": img_bytes})
    if ss.thread_id is None:
        ss.thread_id = ac.new_thread_id()

    with chat_box:
        with st.chat_message("user"):
            if img_bytes:
                st.image(img_bytes, width=220)
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Agent sedang bekerja…"):
                    r = ac.ask(agent, prompt, ss.session, ss.thread_id, image_path=img_path)
                pred = r["prediction"]
                msg = {
                    "role": "assistant",
                    "content": r["answer"],
                    "tools": r["tools_used"],
                    "sources": r["sources"],
                    "prediction": pred,
                    "info": {"indo": indo, "nama": indo.get(pred["label"], pred["label"]) if pred else ""},
                }
            except Exception as e:
                err = str(e)
                txt = (
                    "Kuota/laju permintaan Gemini sedang penuh. Tunggu sebentar lalu coba lagi."
                    if any(x in err for x in ("429", "quota", "RESOURCE_EXHAUSTED"))
                    else f"Maaf, terjadi kendala ({type(e).__name__}). Coba ulangi pertanyaanmu."
                )
                msg = {"role": "assistant", "content": txt}
            st.markdown(msg["content"])
            render_meta(msg)
    ss.messages.append(msg)


def tab_about():
    st.markdown(
        """
<div class="ui-card">
  <div class="section-pill">Dataset &amp; Eksperimen</div>
  <h2 class="section-heading">Data: PlantVillage (Daun Tomat, 10 Kelas)</h2>
  <p class="section-desc">
    Dataset publik dari Kaggle (versi <em>color</em>), dibagi secara stratified <strong>70% train / 15% validation / 15% test</strong>
    dan diubah ukurannya menjadi <strong>224×224 piksel</strong>.
  </p>
</div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.image(str(ASSETS / "distribusi_kelas.png"), caption="Distribusi 10 kelas daun tomat", width="stretch")
    with c2:
        with st.container(border=True):
            st.image(str(ASSETS / "contoh_gambar.jpg"), caption="Contoh gambar tiap kelas pada dataset", width="stretch")

    st.write("")
    st.markdown(
        """
<div class="ui-card">
  <div class="section-pill">Benchmarking Arsitektur</div>
  <h2 class="section-heading">Eksperimen Model: 3 Arsitektur × Dengan/Tanpa Class Weight</h2>
  <p class="section-desc">
    Perbandingan performa validasi pada EfficientNetB0, MobileNetV2, dan Custom CNN untuk memilih model terbaik.
  </p>
</div>
        """,
        unsafe_allow_html=True,
    )

    df = pd.DataFrame(
        EXPERIMENT_ROWS,
        columns=["Model", "Class Weight", "Val Accuracy", "Val Precision", "Val Recall", "Val F1 Macro", "Parameter"],
    )
    st.dataframe(df, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.image(str(ASSETS / "perbandingan_performa.png"), caption="Perbandingan performa model", width="stretch")
    with c2:
        with st.container(border=True):
            st.image(str(ASSETS / "pengaruh_class_weight.png"), caption="Pengaruh class weight (F1 macro)", width="stretch")

    st.write("")
    st.markdown(
        """
<div class="ui-card">
  <div class="section-pill">Evaluasi Akhir</div>
  <h2 class="section-heading">Evaluasi Model Terbaik pada Data Uji (EfficientNetB0 + Class Weight)</h2>
</div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)
    for col, (label, val, sub) in zip(metric_cols, TEST_METRICS):
        with col:
            st.markdown(
                f"""
<div class="metric-tile">
  <div class="metric-tile-label">{html.escape(label)}</div>
  <div class="metric-tile-value">{html.escape(val)}</div>
  <div class="metric-tile-sub">{html.escape(sub)}</div>
</div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.image(str(ASSETS / "confusion_matrix_normalized.png"), caption="Confusion matrix (ternormalisasi)", width="stretch")
    with c2:
        with st.container(border=True):
            st.image(str(ASSETS / "performa_per_kelas.png"), caption="Precision, recall, dan F1 per kelas", width="stretch")

    st.write("")
    st.info(
        "Keterbatasan: PlantVillage berisi foto terkontrol (latar bersih). Akurasi pada foto "
        "lapangan bisa lebih rendah. Hasil adalah perkiraan AI, bukan diagnosis pakar pertanian."
    )


def tab_team():
    gh = TEAM_INFO["github_url"].strip()
    gh_html = (
        f'<a href="{html.escape(gh)}" target="_blank" style="color:#4ade80;font-weight:600;text-decoration:none;">🔗 Buka Repository GitHub ↗</a>'
        if gh
        else '<span style="color:#94a3b8;font-size:0.85rem;">🔗 Repository GitHub: <em>Segera hadir (menyusul)</em></span>'
    )

    st.markdown(
        f"""
<div class="ui-card">
  <div class="section-pill">Tentang Aplikasi</div>
  <h2 class="section-heading">{html.escape(TEAM_INFO['nama_kelompok'])}</h2>
  <p style="color:#4ade80;font-size:0.88rem;font-weight:600;margin-bottom:0.5rem;">{html.escape(TEAM_INFO['program'])}</p>
  <p class="section-desc">{html.escape(TEAM_INFO['deskripsi_singkat'])}</p>
  <div>{gh_html}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### ⚙️ Arsitektur & Cara Kerja Aplikasi")
    p_cols = st.columns(4)
    for col, (icon, title, desc) in zip(p_cols, APP_PIPELINE):
        with col:
            st.markdown(
                f"""
<div class="ui-card-sm">
  <div class="pipeline-icon">{icon}</div>
  <div class="pipeline-title">{html.escape(title)}</div>
  <p class="pipeline-desc">{html.escape(desc)}</p>
</div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("#### 👥 Anggota Kelompok & Pembagian Tugas")
    members = TEAM_INFO["anggota"]
    cards_html = []
    for idx, m in enumerate(members):
        extra_cls = " member-card-center" if len(members) % 2 == 1 and idx == len(members) - 1 else ""
        cards_html.append(
            f'<div class="member-card{extra_cls}">'
            f'<span class="member-badge">{html.escape(m["badge"])}</span>'
            f'<div class="member-name">{html.escape(m["nama"])}</div>'
            f'<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:0.25rem;">NIM: {html.escape(m["nim"])}</div>'
            f'<div class="member-role">{html.escape(m["peran"])}</div>'
            f'<p class="member-task">{html.escape(m["tugas"])}</p>'
            f'</div>'
        )
    st.markdown(f'<div class="member-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def main():
    inject_custom_css()
    init_state()
    render_sidebar()

    model_ok = Path(os.environ["CNN_MODEL_PATH"]).is_file()
    key_ok = "GEMINI_API_KEY" in os.environ
    render_top_nav(model_ok, key_ok)

    active = st.session_state.active_tab
    if active == "chat":
        if not model_ok:
            st.error(f"File model tidak ditemukan: {os.environ['CNN_MODEL_PATH']}")
        elif not key_ok:
            st.error("GEMINI_API_KEY belum diatur di st.secrets.")
        else:
            tab_chat()
    elif active == "about":
        tab_about()
    else:
        tab_team()


main()
