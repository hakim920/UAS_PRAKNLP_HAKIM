"""
YouTube Video Summarizer - Streamlit Web App
============================================
Antarmuka web interaktif untuk YouTube Video Summarizer.
Jalankan dengan: streamlit run app.py
"""

import os
import sys
import html
import streamlit as st
from dotenv import load_dotenv

# Tambahkan src ke path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from summarizer import summarize_youtube_video, extract_video_id

load_dotenv()


def render_result_card(content: str):
    """Render generated text inside a dark result card."""
    safe_content = html.escape(content).replace("\n", "<br>")
    st.markdown(f'<div class="result-card">{safe_content}</div>', unsafe_allow_html=True)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Summarizer AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(135deg, #FF0000 0%, #CC0000 100%);
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
    }
    .result-card {
        background: #171b22;
        border: 1px solid #303844;
        border-left: 4px solid #FF4B4B;
        color: #F5F7FA;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        line-height: 1.7;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
    }
    .result-card h1,
    .result-card h2,
    .result-card h3,
    .result-card h4,
    .result-card strong {
        color: #FFFFFF;
    }
    .result-card p,
    .result-card li,
    .result-card span {
        color: #F5F7FA;
    }
    .meta-badge {
        background: #171b22;
        border: 1px solid #303844;
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        display: inline-block;
        font-size: 0.85rem;
        color: #F5F7FA;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎬 YouTube Video Summarizer AI</h1>
    <p>Rangkum video YouTube secara otomatis menggunakan LangChain + LangGraph + LangSmith</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar: API Keys ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Konfigurasi")
    
    st.subheader("🔑 API Keys")
    openai_key = st.text_input(
        "OpenAI API Key (opsional)",
        type="password",
        placeholder="sk-...",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Dapatkan di: platform.openai.com"
    )

    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Dapatkan gratis di: console.groq.com/keys"
    )
    
    langsmith_key = st.text_input(
        "LangSmith API Key",
        type="password",
        placeholder="ls__...",
        value=os.getenv("LANGCHAIN_API_KEY", ""),
        help="Dapatkan di: smith.langchain.com"
    )
    
    st.subheader("🤖 Model Settings")
    provider = st.selectbox(
        "Provider",
        ["Groq", "OpenAI"],
        index=0,
        help="Groq direkomendasikan kalau ingin memakai free tier."
    )

    groq_model = st.selectbox(
        "Groq LLM Model",
        ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
        index=0,
        disabled=provider != "Groq",
        help="llama-3.1-8b-instant paling ringan dan cepat."
    )

    openai_model = st.selectbox(
        "OpenAI LLM Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        disabled=provider != "OpenAI",
        help="Dipakai hanya jika provider OpenAI dipilih."
    )
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="Semakin rendah = lebih konsisten, semakin tinggi = lebih kreatif"
    )

    provider_ready = (provider == "Groq" and groq_key) or (provider == "OpenAI" and openai_key)
    
    st.divider()
    st.markdown("""
    **📚 Library yang digunakan:**
    - 🦜 **LangChain** - LLM & Prompts
    - 🕸️ **LangGraph** - Workflow Graph  
    - 🔭 **LangSmith** - Monitoring & Tracing
    """)
    
    st.divider()
    st.markdown("**🏗️ Pipeline Alur:**")
    st.markdown("""
    1. 📥 Fetch Transcript
    2. ✂️ Chunk Transcript
    3. 📝 Generate Summary
    4. 💡 Extract Key Points
    5. 📚 Create Study Notes
    """)

# ── Main Area ──────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 4, 1])

with col2:
    st.subheader("🔗 Masukkan URL YouTube")
    
    url_input = st.text_input(
        "",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )
    
    # Contoh URL
    st.markdown("**Contoh URL:**")
    example_cols = st.columns(3)
    examples = [
        ("📺 Tutorial Python", "https://youtube.com/watch?v=rfscVS0vtbw"),
        ("🤖 AI Explained", "https://youtube.com/watch?v=aircAruvnKk"),
        ("📊 Data Science", "https://youtube.com/watch?v=ua-CiDNNj30"),
    ]
    for i, (label, url) in enumerate(examples):
        if example_cols[i].button(label, use_container_width=True):
            url_input = url
            st.session_state["url"] = url
    
    # Preview video jika URL valid
    if url_input:
        try:
            vid_id = extract_video_id(url_input)
            st.markdown(f"""
            <div style="text-align:center; margin: 1rem 0;">
                <iframe width="560" height="315" 
                    src="https://www.youtube.com/embed/{vid_id}" 
                    frameborder="0" allowfullscreen>
                </iframe>
            </div>
            """, unsafe_allow_html=True)
        except:
            pass
    
    # Tombol Analisis
    analyze_btn = st.button(
        "🚀 Analisis Video",
        type="primary",
        use_container_width=True,
        disabled=not (url_input and provider_ready)
    )
    
    if not provider_ready:
        st.warning(f"⚠️ Masukkan {provider} API Key di sidebar untuk memulai.")
    
    if not url_input:
        st.info("ℹ️ Masukkan URL YouTube di atas untuk mulai menganalisis video.")

# ── Process & Display Results ──────────────────────────────────────────────────
if analyze_btn and url_input and provider_ready:
    # Set environment variables
    if provider == "Groq":
        os.environ["LLM_PROVIDER"] = "groq"
        os.environ["GROQ_API_KEY"] = groq_key
        os.environ["GROQ_LLM_MODEL"] = groq_model
        os.environ["GROQ_TRANSCRIPTION_MODEL"] = "whisper-large-v3-turbo"
    if provider == "OpenAI":
        os.environ["LLM_PROVIDER"] = "openai"
        os.environ["OPENAI_API_KEY"] = openai_key
        os.environ["LLM_MODEL"] = openai_model
    os.environ["LLM_TEMPERATURE"] = str(temperature)
    
    if langsmith_key:
        os.environ["LANGCHAIN_API_KEY"] = langsmith_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = "youtube-summarizer"
    
    # Progress bar
    progress_container = st.container()
    
    with progress_container:
        st.markdown("---")
        st.subheader("⏳ Sedang memproses...")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simulasi progress (karena async)
        steps = [
            (10, "📥 Mengambil transcript dari YouTube..."),
            (30, "✂️ Memecah transcript menjadi chunks..."),
            (50, "📝 Membuat ringkasan video..."),
            (75, "💡 Mengekstrak poin-poin penting..."),
            (90, "📚 Membuat catatan belajar..."),
        ]
        
        for pct, msg in steps:
            progress_bar.progress(pct)
            status_text.info(msg)
        
        # Jalankan pipeline
        try:
            result = summarize_youtube_video(url_input)
            progress_bar.progress(100)
            status_text.success("✅ Analisis selesai!")
        except Exception as e:
            status_text.error(f"❌ Error: {str(e)}")
            result = {"error": str(e)}
    
    # ── Tampilkan Hasil ────────────────────────────────────────────────────────
    if "error" not in result:
        st.markdown("---")
        
        # Metadata badges
        meta = result.get("metadata", {})
        st.markdown("**📊 Info Video:**")
        st.markdown(f"""
        <span class="meta-badge">🆔 {meta.get('video_id', '-')}</span>
        <span class="meta-badge">⏱️ {meta.get('duration_minutes', '-')} menit</span>
        <span class="meta-badge">📝 {meta.get('word_count', '-')} kata</span>
        <span class="meta-badge">🧩 {meta.get('chunk_count', '-')} chunks</span>
        """, unsafe_allow_html=True)
        
        # Tabs untuk setiap output
        tab1, tab2, tab3 = st.tabs(["📝 Ringkasan", "💡 Poin Penting", "📚 Catatan Belajar"])
        
        with tab1:
            st.markdown("### 📝 Ringkasan Video")
            render_result_card(result['summary'])
            st.download_button(
                "💾 Download Ringkasan",
                result['summary'],
                file_name="ringkasan.txt",
                mime="text/plain"
            )
        
        with tab2:
            st.markdown("### 💡 Poin-Poin Penting")
            render_result_card(result['key_points'])
            st.download_button(
                "💾 Download Poin Penting",
                result['key_points'],
                file_name="poin_penting.txt",
                mime="text/plain"
            )
        
        with tab3:
            st.markdown("### 📚 Catatan Belajar")
            render_result_card(result['study_notes'])
            st.download_button(
                "💾 Download Catatan Belajar",
                result['study_notes'],
                file_name="catatan_belajar.txt",
                mime="text/plain"
            )
        
        # Download semua sekaligus
        full_content = f"""YOUTUBE VIDEO SUMMARIZER - HASIL ANALISIS
{'='*60}

METADATA:
- Video ID: {meta.get('video_id', '-')}
- Durasi: {meta.get('duration_minutes', '-')} menit
- Jumlah Kata: {meta.get('word_count', '-')}

RINGKASAN VIDEO:
{'-'*40}
{result['summary']}

POIN-POIN PENTING:
{'-'*40}
{result['key_points']}

CATATAN BELAJAR:
{'-'*40}
{result['study_notes']}
"""
        st.download_button(
            "📥 Download Semua Hasil",
            full_content,
            file_name=f"youtube_summary_{meta.get('video_id', 'output')}.txt",
            mime="text/plain",
            type="primary",
            use_container_width=True
        )
        
        if langsmith_key:
            st.success("🔭 Trace tersedia di [LangSmith Dashboard](https://smith.langchain.com)")
    
    else:
        st.error(f"❌ Gagal memproses video: {result['error']}")
        st.markdown("""
        **Kemungkinan penyebab:**
        - Transcript/subtitle tidak tersedia dan fallback transkripsi audio gagal
        - URL tidak valid
        - API key tidak valid
        - Audio video terlalu besar untuk ditranskripsi
        - Download audio YouTube diblokir/koneksi bermasalah
        - Video dibatasi (private/age-restricted)
        """)
