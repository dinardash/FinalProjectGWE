import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

st.set_page_config(
    page_title="Pendidikan di Indonesia",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM STYLING
# =========================================================
st.markdown("""
    <style>
    /* ---------- General ---------- */
    .stApp {
        background-color: #F7F8FA;
    }
    #MainMenu, footer {visibility: hidden;}

    /* ---------- Hero Header ---------- */
    .hero {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #3B82F6 100%);
        padding: 36px 40px;
        border-radius: 16px;
        margin-bottom: 28px;
        box-shadow: 0 8px 24px rgba(30, 58, 138, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255,255,255,0.15);
        color: #E0E7FF;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 8px;
        line-height: 1.15;
    }
    .sub-title {
        font-size: 16px;
        color: #DBEAFE;
        max-width: 700px;
        line-height: 1.5;
    }

    /* ---------- Section Titles ---------- */
    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #111827;
        margin-top: 4px;
        margin-bottom: 4px;
    }
    .section-subtitle {
        font-size: 14px;
        color: #6B7280;
        margin-bottom: 18px;
    }

    /* ---------- Cards ---------- */
    .card {
        background-color: #FFFFFF;
        padding: 22px 24px;
        border-radius: 14px;
        border: 1px solid #E5E7EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        height: 100%;
    }
    .card-title {
        font-size: 15px;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .card-text {
        font-size: 14.5px;
        color: #374151;
        line-height: 1.6;
    }

    /* ---------- Pills / tags ---------- */
    .pill {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 600;
        margin: 3px 4px 3px 0;
    }

    /* ---------- Result boxes (prediction tab) ---------- */
    .result-box {
        padding: 22px;
        border-radius: 12px;
        text-align: center;
        font-weight: 700;
        font-size: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        border: 1px solid rgba(0,0,0,0.04);
    }
    .result-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.75;
        display: block;
        margin-bottom: 6px;
    }

    /* ---------- Metric cards override ---------- */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 14px 16px 8px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 13px;
        color: #6B7280;
    }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #EEF2FF;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 8px;
        padding: 0 18px;
        font-weight: 600;
        color: #4B5563;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1E3A8A !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }

    /* ---------- Footer note ---------- */
    .footer-note {
        text-align: center;
        color: #9CA3AF;
        font-size: 12.5px;
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid #E5E7EB;
    }
    </style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATASET (cached)
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv("dataset_bersih.csv")

try:
    df = load_data()
except Exception:
    df = None

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("### 🎓 Tentang Proyek")
    st.markdown(
        "Platform ini menganalisis **sentimen** dan **topik** dari opini publik "
        "di media sosial X (Twitter) mengenai sistem dan realitas pendidikan di Indonesia."
    )
    st.divider()
    st.markdown("**Model yang digunakan**")
    st.markdown("- IndoBERTweet (fine-tuned)\n- Random Over Sampling (ROS)")
    st.divider()
    st.markdown("**Ringkasan Data**")
    st.markdown(
        "- 484 baris data\n"
        "- Sumber: Kaggle\n"
        "- Dominasi sentimen: **Negatif (80%)**"
    )
    st.divider()

# =========================================================
# HERO / TITLE SECTION
# =========================================================
st.markdown("""
    <div class="hero">
        <div class="hero-badge">Final Project of GWE</div>
        <div class="main-title">Analisis Sentimen &amp; Topik Pendidikan</div>
        <div class="sub-title">
            Platform analisis sentimen dan topik pada tweet mengenai sistem &amp; realitas
            pendidikan di Indonesia
        </div>
    </div>
""", unsafe_allow_html=True)

# =========================================================
# TAB LAYOUT
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠  Beranda",
    "📊  Informasi Dataset",
    "🤖  Prediksi Real-time",
    "📘  Metodologi & Dokumentasi"
])

# --- TAB 1: BERANDA ---
with tab1:
    st.markdown('<div class="section-title">Selayang Pandang</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Latar belakang dan tujuan dari proyek analisis ini.</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        st.markdown("""
            <div class="card">
                <div class="card-title">📌 Latar Belakang</div>
                <div class="card-text">
                    Pendidikan adalah fondasi utama bagi pengembangan potensi diri, peningkatan kualitas hidup,
                    dan pembangunan bangsa yang berkelanjutan. Namun, data menunjukkan seperempat (24,3%) dari
                    284,4 juta penduduk Indonesia tercatat tidak/belum sekolah per Desember 2024. Kesenjangan ini
                    memicu gelombang opini di media sosial.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
            <div class="card">
                <div class="card-title">🎯 Tujuan Proyek</div>
                <div class="card-text">
                    &bull; Mengetahui persepsi dan tanggapan riil masyarakat mengenai pendidikan di Indonesia.<br><br>
                    &bull; Memetakan topik utama seputar pendidikan yang paling banyak menyita perhatian publik.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("""
        <div class="card">
            <div class="card-title">⚙️ Deskripsi Sistem</div>
            <div class="card-text">
                Proyek ini dibangun sebagai alat bantu berbasis Kecerdasan Buatan (AI) untuk melakukan penambangan
                opini masyarakat melalui pemrosesan bahasa alami (NLP), menghasilkan klasifikasi sentimen yang
                presisi serta kluster topik yang terstruktur.
            </div>
            <div style="margin-top:14px;">
                <span class="pill">NLP</span>
                <span class="pill">IndoBERTweet</span>
                <span class="pill">Analisis Sentimen</span>
                <span class="pill">Klasifikasi Topik</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

# --- TAB 2: INFORMASI DATASET ---
with tab2:
    st.markdown('<div class="section-title">Eksplorasi Data (EDA)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Ringkasan dan hasil eksplorasi terhadap dataset opini pendidikan.</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(label="Total Baris Data", value="484")
    m2.metric(label="Total Kolom", value="15")
    m3.metric(label="Missing Values", value="389")
    m4.metric(label="Data Duplikat", value="0")

    st.caption("Sumber data: [Kaggle Dataset — Public Opinion About Pendidikan Indonesia](https://www.kaggle.com/datasets/alifazhar/public-opinion-about-pendidikan-indonesia)")
    st.divider()

    # --- Wordcloud & Text Analysis ---
    st.markdown("#### 1️⃣ Analisis Frekuensi Kata (Wordcloud)")
    col_img1, col_txt1 = st.columns([1.2, 1], gap="medium")
    with col_img1:
        st.image("gambar/Wordcloud.png", use_container_width=True)
    with col_txt1:
        st.markdown("""
            <div class="card">
                <div class="card-title">🔍 Temuan Kunci Konten Tweet</div>
                <div class="card-text">
                    <b>Biaya Pendidikan:</b> Dominasi kata <i>'ukt'</i>, <i>'kuliah'</i>, dan <i>'pendidikan tinggi'</i>
                    menunjukkan biaya kuliah adalah isu paling hangat.<br><br>
                    <b>Beban Finansial:</b> Kata-kata seperti <i>'tinggi'</i>, <i>'mahal'</i>, <i>'kenaikan'</i>, dan
                    <i>'kebutuhan tersier'</i> memperlihatkan kecemasan masyarakat terhadap tekanan ekonomi untuk
                    mengakses pendidikan.<br><br>
                    <b>Akses &amp; Kualitas:</b> Sorotan kritis mengarah pada apakah pendidikan tinggi masih inklusif
                    untuk seluruh lapisan masyarakat.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # --- Topic Analysis ---
    st.markdown("#### 2️⃣ Analisis Distribusi Topik")
    col_txt2, col_img2 = st.columns([1, 1.2], gap="medium")
    with col_txt2:
        st.markdown("""
            <div class="card">
                <div class="card-title">🗂️ Daftar Topik Utama yang Teridentifikasi</div>
                <div class="card-text">
                    <b>Topik 1</b> — Akses masyarakat terhadap pendidikan tinggi<br><br>
                    <b>Topik 2</b> — Pendidikan sebagai pendukung Indonesia Emas 2045<br><br>
                    <b>Topik 3</b> — Kenaikan biaya kuliah bagi mahasiswa<br><br>
                    <b>Topik 4</b> — Mahalnya biaya pendidikan secara umum
                </div>
            </div>
        """, unsafe_allow_html=True)
    with col_img2:
        st.image("gambar/Distribusi Topik.png", use_container_width=True)

    st.divider()

    # --- Sentiment Analysis ---
    st.markdown("#### 3️⃣ Analisis Sentimen Makro & Mikro")
    col_img3, col_img4 = st.columns(2, gap="medium")
    with col_img3:
        st.image("gambar/Distribusi Sentimen.png", use_container_width=True)
        st.markdown(
            '<div class="card-text" style="font-size:13.5px; color:#6B7280; margin-top:6px;">'
            'Sebanyak <b>80%</b> tweet diklasifikasikan bersentimen negatif. Isu pendidikan cenderung dibahas '
            'dalam konteks keluhan, kritik, dan kecemasan.</div>',
            unsafe_allow_html=True
        )
    with col_img4:
        st.image("gambar/Distribusi Sentimen berdasarkan Topik.png", use_container_width=True)
        st.markdown(
            '<div class="card-text" style="font-size:13.5px; color:#6B7280; margin-top:6px;">'
            "Topik 'Indonesia Emas 2045' didominasi sentimen negatif, mengindikasikan kekhawatiran masyarakat "
            'bahwa sektor pendidikan saat ini belum cukup siap menyokong visi tersebut.</div>',
            unsafe_allow_html=True
        )

# --- TAB 3: PREDIKSI ---
with tab3:
    st.markdown('<div class="section-title">Uji Coba Model Klasifikasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Masukkan teks opini atau tweet di bawah ini untuk melihat bagaimana '
        'kecerdasan buatan mengklasifikasikan sentimen dan topik secara langsung.</div>',
        unsafe_allow_html=True
    )

    @st.cache_resource
    def load_models():
        tokenizer = AutoTokenizer.from_pretrained("tokenizer_saved")
        model_sentimen = AutoModelForSequenceClassification.from_pretrained("model_sentimen_saved")
        model_topik = AutoModelForSequenceClassification.from_pretrained("model_topik_saved")
        return tokenizer, model_sentimen, model_topik

    model_loaded = False
    try:
        tokenizer, model_sentimen, model_topik = load_models()
        model_loaded = True
    except Exception as e:
        st.error(f"Sistem gagal memuat model terarsip di lokal. Pastikan folder model tersedia. (Error: {e})")

    def predict_text(text, model, tokenizer):
        inputs = tokenizer(text, padding='max_length', max_length=256, truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        return np.argmax(logits.numpy(), axis=-1)[0]

    with st.container(border=True):
        user_input = st.text_area(
            "Input Tweet / Opini:",
            placeholder="Tulis opini mengenai pendidikan di sini...",
            height=120
        )
        run = st.button("Jalankan Analisis", type="primary", use_container_width=True)

    if run:
        if user_input.strip() == "":
            st.warning("⚠️ Mohon masukkan teks terlebih dahulu sebelum menekan tombol analisis.")
        elif not model_loaded:
            st.error("⛔ Proses dihentikan karena model machine learning belum siap.")
        else:
            with st.spinner("Model sedang mengevaluasi konten teks..."):
                pred_sentimen = predict_text(user_input, model_sentimen, tokenizer)
                pred_topik = predict_text(user_input, model_topik, tokenizer)

                sentiment_label = "POSITIF" if pred_sentimen == 1 else "NEGATIF"
                bg_color = "#D1FAE5" if pred_sentimen == 1 else "#FEE2E2"
                text_color = "#065F46" if pred_sentimen == 1 else "#991B1B"

                topik_list = [
                    "Akses masyarakat terhadap pendidikan tinggi",
                    "Pendidikan sebagai pendukung Indonesia Emas 2045",
                    "Kenaikan biaya kuliah bagi mahasiswa",
                    "Mahalnya biaya pendidikan secara umum"
                ]

                st.write("")
                st.success("✅ Analisis Komputasi Selesai!")

                col_res1, col_res2 = st.columns(2, gap="medium")
                with col_res1:
                    st.markdown(
                        f'<div class="result-box" style="background-color:{bg_color}; color:{text_color};">'
                        f'<span class="result-label">Sentimen Terdeteksi</span>{sentiment_label}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                with col_res2:
                    st.markdown(
                        f'<div class="result-box" style="background-color:#E0F2FE; color:#0369A1;">'
                        f'<span class="result-label">Kategori Topik</span>Topik {pred_topik + 1}: {topik_list[pred_topik]}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

# --- TAB 4: METODOLOGI & DOKUMENTASI ---
with tab4:
    st.markdown('<div class="section-title">Metodologi Arsitektur Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Pendekatan dan teknik yang digunakan dalam membangun model.</div>', unsafe_allow_html=True)

    col_meth1, col_meth2 = st.columns(2, gap="medium")
    with col_meth1:
        st.markdown("""
            <div class="card">
                <div class="card-title">🧠 IndoBERTweet (Pre-trained Model)</div>
                <div class="card-text">
                    Model NLP berbasis transformer yang dilatih khusus menggunakan 409 juta tweet berbahasa Indonesia.
                    Memiliki keunggulan tinggi dalam memahami struktur bahasa informal, singkatan, ekspresi internet
                    slang, serta gaya penulisan unik khas media sosial X/Twitter jika dibandingkan model BERT
                    konvensional.
                </div>
            </div>
        """, unsafe_allow_html=True)
    with col_meth2:
        st.markdown("""
            <div class="card">
                <div class="card-title">⚖️ Random Over Sampling (ROS)</div>
                <div class="card-text">
                    Untuk mengatasi ketidakseimbangan kelas data (imbalanced dataset) yang ekstrem, metode ROS
                    diterapkan. Teknik ini mereplikasi sampel kelas minoritas secara acak agar distribusi data
                    seimbang, sehingga model terhindar dari bias prediksi ke kelas mayoritas.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-title">Performa &amp; Evaluasi Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Perbandingan performa model klasifikasi topik dan sentimen.</div>', unsafe_allow_html=True)
 
    col_topik, col_sentimen = st.columns(2, gap="medium")
 
    # --- KOLOM 1: KLASIFIKASI TOPIK ---
    with col_topik:
        with st.container(border=True):
            st.markdown('<div class="card-title">Performa Klasifikasi Topik</div>', unsafe_allow_html=True)
 
            r1c1, r1c2 = st.columns(2)
            r1c1.metric(label="Accuracy", value="83.97%")
            r1c2.metric(label="Precision", value="84.45%")
            r2c1, r2c2 = st.columns(2)
            r2c1.metric(label="Recall", value="83.97%")
            r2c2.metric(label="F1-Score", value="83.37%")
 
            st.image("gambar/CM prediksi topik.png", caption="Confusion Matrix Model Topik Dominan", use_container_width=True)
 
    # --- KOLOM 2: KLASIFIKASI SENTIMEN ---
    with col_sentimen:
        with st.container(border=True):
            st.markdown('<div class="card-title">Performa Klasifikasi Sentimen</div>', unsafe_allow_html=True)
 
            r3c1, r3c2 = st.columns(2)
            r3c1.metric(label="Accuracy", value="95.51%")
            r3c2.metric(label="Precision", value="92.77%")
            r4c1, r4c2 = st.columns(2)
            r4c1.metric(label="Recall", value="98.71%")
            r4c2.metric(label="F1-Score", value="95.65%")
 
            st.image("gambar/CM prediksi sentimen.png", caption="Confusion Matrix Model Sentimen", use_container_width=True)
 
    st.divider()

    # Developer Profile
    st.markdown("### 👤 Tim Pengembang")
    col_dev_img, col_dev_txt = st.columns([1, 4])
    with col_dev_img:
        st.image("gambar/dinar.png", use_container_width=True)
    with col_dev_txt:
        st.markdown("""
            <div style="padding-top:10px;">
                <div style="font-size:17px; font-weight:700; color:#111827;">Dinar Fadlilatunnisa</div>
                <div style="font-size:14px; color:#6B7280;">Information System '24</div>
            </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="footer-note">© 2026 · Analisis Sentimen &amp; Topik Pendidikan Indonesia · Dibangun dengan Streamlit &amp; IndoBERTweet</div>', unsafe_allow_html=True)