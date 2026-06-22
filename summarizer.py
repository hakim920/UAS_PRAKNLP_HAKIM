"""
YouTube Video Summarizer
========================
Sistem berbasis NLP/LLM menggunakan:
- LangChain  : Prompt, LLM, Document processing
- LangGraph  : Workflow/pipeline sebagai state machine
- LangSmith  : Monitoring, tracing, evaluasi

Fitur:
- Ambil transcript YouTube otomatis
- Ringkasan video (summary)
- Poin-poin penting (key points)
- Catatan belajar terstruktur (study notes)
"""

import os
import tempfile
from pathlib import Path
from typing import TypedDict, Annotated, List, Optional
from dotenv import load_dotenv

# ── LangChain imports ──────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser

# ── LangGraph imports ──────────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END

# ── LangSmith imports ──────────────────────────────────────────────────────────
from langsmith import Client as LangSmithClient
from langsmith import traceable

# ── YouTube transcript ─────────────────────────────────────────────────────────
from groq import Groq
from openai import OpenAI
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

# ── Load environment variables ─────────────────────────────────────────────────
load_dotenv()


def _normalize_transcript_data(transcript_data):
    """Return transcript snippets as a plain list for multiple youtube-transcript-api versions."""
    if hasattr(transcript_data, "snippets"):
        transcript_data = transcript_data.snippets
    return list(transcript_data)


def _transcript_value(entry, key: str, default=None):
    """Read snippet fields from either dict-like or object-like transcript entries."""
    if isinstance(entry, dict):
        return entry.get(key, default)
    return getattr(entry, key, default)


def _create_llm(temperature: Optional[float] = None):
    """Create the configured chat model, preferring Groq when GROQ_API_KEY is available."""
    selected_temperature = (
        float(os.getenv("LLM_TEMPERATURE", 0.3))
        if temperature is None
        else temperature
    )

    provider = os.getenv("LLM_PROVIDER", "").lower()

    if provider == "groq" or (not provider and os.getenv("GROQ_API_KEY")):
        return ChatGroq(
            model=os.getenv("GROQ_LLM_MODEL", os.getenv("LLM_MODEL", "llama-3.1-8b-instant")),
            temperature=selected_temperature,
        )

    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")):
        return ChatOpenAI(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=selected_temperature,
        )

    raise ValueError("Isi GROQ_API_KEY atau OPENAI_API_KEY terlebih dahulu.")


def _download_youtube_audio(video_url: str, video_id: str, output_dir: str) -> Path:
    """Download the best available audio stream and return its local path."""
    output_template = str(Path(output_dir) / f"{video_id}.%(ext)s")
    options = {
        "format": "ba[filesize<24M]/ba[filesize_approx<24M]/worstaudio/best",
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(video_url, download=True)
        downloaded_path = downloader.prepare_filename(info)

    path = Path(downloaded_path)
    if path.exists():
        return path

    matches = list(Path(output_dir).glob(f"{video_id}.*"))
    if matches:
        return matches[0]

    raise FileNotFoundError("Audio berhasil diproses yt-dlp, tetapi file audio tidak ditemukan.")


def _transcribe_youtube_audio(video_url: str, video_id: str) -> tuple[str, dict]:
    """Fallback transcript generation by downloading audio and transcribing it."""
    provider = os.getenv("LLM_PROVIDER", "").lower()
    use_groq = provider == "groq" or (not provider and bool(os.getenv("GROQ_API_KEY")))
    use_openai = provider == "openai" or (not provider and bool(os.getenv("OPENAI_API_KEY")))

    if not (use_groq or use_openai):
        raise ValueError("Isi GROQ_API_KEY atau OPENAI_API_KEY agar audio bisa ditranskripsi.")

    with tempfile.TemporaryDirectory(prefix="youtube_audio_") as temp_dir:
        audio_path = _download_youtube_audio(video_url, video_id, temp_dir)
        audio_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if audio_size_mb > 24:
            raise ValueError(
                f"File audio terlalu besar untuk transkripsi ({audio_size_mb:.2f} MB). "
                "Coba video yang lebih pendek atau video yang memiliki subtitle."
            )

        if use_groq:
            client = Groq()
            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model=os.getenv("GROQ_TRANSCRIPTION_MODEL", "whisper-large-v3-turbo"),
                    file=audio_file,
                    response_format="text",
                    language=os.getenv("TRANSCRIPTION_LANGUAGE", "id"),
                    temperature=0.0,
                )
            transcript_source = "groq_audio_transcription"
        else:
            client = OpenAI()
            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model=os.getenv("TRANSCRIPTION_MODEL", "whisper-1"),
                    file=audio_file,
                    response_format="text",
                )
            transcript_source = "openai_audio_transcription"

        transcript_text = str(transcript).strip()
        if not transcript_text:
            raise ValueError("Transkripsi audio kosong.")

        return transcript_text, {
            "transcript_source": transcript_source,
            "audio_file_size_mb": round(audio_size_mb, 2),
        }


# ==============================================================================
# STATE DEFINITION (LangGraph)
# ==============================================================================

class VideoState(TypedDict):
    """State yang mengalir melalui seluruh graph LangGraph."""
    video_url: str
    video_id: str
    transcript_raw: str
    transcript_chunks: List[str]
    summary: str
    key_points: str
    study_notes: str
    error: Optional[str]
    metadata: dict


# ==============================================================================
# UTILITY: Extract YouTube Video ID
# ==============================================================================

def extract_video_id(url: str) -> str:
    """
    Ekstrak video ID dari berbagai format URL YouTube.
    
    Format yang didukung:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://youtube.com/shorts/VIDEO_ID
    """
    import re
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"(?:embed\/)([0-9A-Za-z_-]{11})",
        r"(?:shorts\/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Tidak dapat mengekstrak Video ID dari URL: {url}")


# ==============================================================================
# NODE 1: Ambil Transcript (LangChain Document)
# ==============================================================================

@traceable(name="fetch_transcript")  # LangSmith: trace node ini
def fetch_transcript_node(state: VideoState) -> VideoState:
    """
    Node 1: Ambil transcript dari YouTube API.
    Menggunakan youtube-transcript-api dan dikemas sebagai LangChain Document.
    """
    print("📥 [Node 1] Mengambil transcript YouTube...")
    
    try:
        video_id = extract_video_id(state["video_url"])
        
        transcript_metadata = {}
        total_duration = 0.0

        # Coba ambil transcript (prioritas: Indonesia → English → auto-generated)
        try:
            try:
                transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
                
                # Prioritas bahasa
                try:
                    transcript = transcript_list.find_transcript(['id', 'en'])
                except Exception:
                    transcript = transcript_list.find_generated_transcript(['id', 'en'])
                
                transcript_data = transcript.fetch()
                
            except (NoTranscriptFound, TranscriptsDisabled):
                # Fallback: ambil transcript apapun yang tersedia
                transcript_data = YouTubeTranscriptApi.get_transcript(
                    video_id,
                    languages=['id', 'en', 'en-US', 'en-GB']
                )
            
            transcript_data = _normalize_transcript_data(transcript_data)
            if not transcript_data:
                raise ValueError("Transcript kosong atau tidak tersedia.")
            
            # Gabungkan semua teks transcript
            full_transcript = " ".join(
                _transcript_value(entry, "text", "") for entry in transcript_data
            ).strip()
            
            # Hitung durasi video
            last_entry = transcript_data[-1]
            total_duration = (
                float(_transcript_value(last_entry, "start", 0) or 0)
                + float(_transcript_value(last_entry, "duration", 0) or 0)
            )
            transcript_metadata = {
                "transcript_source": "youtube_transcript_api",
                "segment_count": len(transcript_data),
            }
            print("   ✅ Transcript YouTube berhasil diambil")

        except Exception as transcript_error:
            print(f"   ⚠️ Transcript/subtitle tidak tersedia: {transcript_error}")
            print("   🎧 Fallback: download audio dan transcribe dengan OpenAI...")
            full_transcript, transcript_metadata = _transcribe_youtube_audio(
                state["video_url"],
                video_id,
            )
            print("   ✅ Audio berhasil ditranskripsi")

        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)
        duration_text = f"{minutes}:{seconds:02d}" if total_duration else "-"
        
        print(f"   ✅ Teks siap diproses ({len(full_transcript.split())} kata, durasi: {duration_text})")
        
        return {
            **state,
            "video_id": video_id,
            "transcript_raw": full_transcript,
            "metadata": {
                "video_id": video_id,
                "word_count": len(full_transcript.split()),
                "duration_minutes": duration_text,
                **transcript_metadata,
            },
            "error": None
        }
        
    except Exception as e:
        error_msg = f"Gagal mengambil transcript: {str(e)}"
        print(f"   ❌ Error: {error_msg}")
        return {**state, "error": error_msg}


# ==============================================================================
# NODE 2: Chunking Transcript (LangChain Text Splitter)
# ==============================================================================

@traceable(name="chunk_transcript")
def chunk_transcript_node(state: VideoState) -> VideoState:
    """
    Node 2: Pecah transcript panjang menjadi chunks.
    Menggunakan LangChain RecursiveCharacterTextSplitter.
    """
    if state.get("error"):
        return state
    
    print("✂️  [Node 2] Memecah transcript menjadi chunks...")
    
    # LangChain Text Splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    # Buat LangChain Document dari transcript
    doc = Document(page_content=state["transcript_raw"])
    chunks = splitter.split_documents([doc])
    
    chunk_texts = [chunk.page_content for chunk in chunks]
    
    print(f"   ✅ Transcript dibagi menjadi {len(chunk_texts)} chunks")
    
    return {
        **state,
        "transcript_chunks": chunk_texts,
        "metadata": {
            **state.get("metadata", {}),
            "chunk_count": len(chunk_texts),
        }
    }


# ==============================================================================
# NODE 3: Generate Summary (LangChain + LLM)
# ==============================================================================

@traceable(name="generate_summary")
def generate_summary_node(state: VideoState) -> VideoState:
    """
    Node 3: Buat ringkasan video menggunakan LangChain Prompt + LLM.
    Untuk transcript panjang, menggunakan strategi Map-Reduce.
    """
    if state.get("error"):
        return state
    
    print("📝 [Node 3] Membuat ringkasan video...")
    
    # Inisialisasi LLM (LangChain)
    llm = _create_llm()
    
    chunks = state["transcript_chunks"]
    
    # ── STEP A: Map – Ringkas setiap chunk ──────────────────────────────────────
    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Kamu adalah asisten yang ahli meringkas konten video. "
                   "Buat ringkasan singkat dan padat dari potongan transcript berikut dalam Bahasa Indonesia."),
        ("human", "Potongan transcript:\n\n{chunk}\n\nBuat ringkasan singkat (3-4 kalimat):")
    ])
    
    map_chain = map_prompt | llm | StrOutputParser()
    
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"   ⏳ Memproses chunk {i+1}/{len(chunks)}...")
        summary = map_chain.invoke({"chunk": chunk})
        chunk_summaries.append(summary)
    
    # ── STEP B: Reduce – Gabungkan semua ringkasan ─────────────────────────────
    reduce_prompt = ChatPromptTemplate.from_messages([
        ("system", "Kamu adalah asisten yang ahli meringkas konten video YouTube. "
                   "Gabungkan ringkasan-ringkasan berikut menjadi SATU ringkasan komprehensif "
                   "yang kohesif dan mudah dipahami dalam Bahasa Indonesia."),
        ("human", "Ringkasan bagian-bagian video:\n\n{summaries}\n\n"
                  "Buat ringkasan komprehensif dalam 1-2 paragraf:")
    ])
    
    reduce_chain = reduce_prompt | llm | StrOutputParser()
    
    combined_summaries = "\n\n".join([f"Bagian {i+1}: {s}" for i, s in enumerate(chunk_summaries)])
    final_summary = reduce_chain.invoke({"summaries": combined_summaries})
    
    print(f"   ✅ Ringkasan berhasil dibuat")
    
    return {**state, "summary": final_summary}


# ==============================================================================
# NODE 4: Extract Key Points (LangChain)
# ==============================================================================

@traceable(name="extract_key_points")
def extract_key_points_node(state: VideoState) -> VideoState:
    """
    Node 4: Ekstrak poin-poin penting dari transcript menggunakan LangChain.
    """
    if state.get("error"):
        return state
    
    print("💡 [Node 4] Mengekstrak poin-poin penting...")
    
    llm = _create_llm(temperature=0.2)
    
    # Gunakan summary + sebagian transcript untuk ekstrak key points
    context = f"""
RINGKASAN VIDEO:
{state['summary']}

TRANSCRIPT LENGKAP (sebagian):
{state['transcript_raw'][:6000]}
"""
    
    key_points_prompt = ChatPromptTemplate.from_messages([
        ("system", "Kamu adalah asisten yang ahli menganalisis konten video. "
                   "Tugasmu adalah mengidentifikasi dan menyajikan poin-poin penting "
                   "dari video secara terstruktur dalam Bahasa Indonesia."),
        ("human", """Berdasarkan konten video berikut:

{context}

Ekstrak 5-8 POIN PENTING utama dari video ini.
Format output:
🔑 POIN-POIN PENTING

1. [Poin pertama - deskripsi singkat namun informatif]
2. [Poin kedua - deskripsi singkat namun informatif]
... dst

Pastikan setiap poin:
- Dimulai dengan angka
- Jelas dan mudah dipahami
- Mengandung informasi yang actionable atau insight penting
""")
    ])
    
    chain = key_points_prompt | llm | StrOutputParser()
    key_points = chain.invoke({"context": context})
    
    print(f"   ✅ Poin penting berhasil diekstrak")
    
    return {**state, "key_points": key_points}


# ==============================================================================
# NODE 5: Generate Study Notes (LangChain)
# ==============================================================================

@traceable(name="generate_study_notes")
def generate_study_notes_node(state: VideoState) -> VideoState:
    """
    Node 5: Buat catatan belajar terstruktur menggunakan LangChain.
    """
    if state.get("error"):
        return state
    
    print("📚 [Node 5] Membuat catatan belajar terstruktur...")
    
    llm = _create_llm(temperature=0.3)
    
    study_notes_prompt = ChatPromptTemplate.from_messages([
        ("system", "Kamu adalah asisten pendidikan yang ahli membuat catatan belajar "
                   "yang terstruktur, komprehensif, dan mudah dipelajari. "
                   "Buat catatan dalam Bahasa Indonesia yang bisa digunakan sebagai materi belajar."),
        ("human", """Berdasarkan video dengan informasi berikut:

RINGKASAN:
{summary}

POIN PENTING:
{key_points}

Buat CATATAN BELAJAR TERSTRUKTUR dengan format berikut:

📚 CATATAN BELAJAR
==================

🎯 TUJUAN PEMBELAJARAN
[Apa yang akan dipelajari setelah menonton video ini]

📖 MATERI UTAMA
[Jelaskan konsep-konsep utama secara terstruktur dengan sub-judul]

🔍 ISTILAH & KONSEP KUNCI
[Daftar istilah penting beserta definisinya]

💭 PERTANYAAN REFLEKSI
[3-5 pertanyaan untuk memperdalam pemahaman]

✅ RANGKUMAN AKHIR
[Kesimpulan singkat dalam 2-3 kalimat]

📌 TINDAK LANJUT
[Saran langkah selanjutnya untuk memperdalam materi]
""")
    ])
    
    chain = study_notes_prompt | llm | StrOutputParser()
    study_notes = chain.invoke({
        "summary": state["summary"],
        "key_points": state["key_points"]
    })
    
    print(f"   ✅ Catatan belajar berhasil dibuat")
    
    return {**state, "study_notes": study_notes}


# ==============================================================================
# CONDITIONAL EDGE: Cek Error
# ==============================================================================

def check_error(state: VideoState) -> str:
    """Routing: lanjutkan jika tidak ada error, stop jika ada error."""
    if state.get("error"):
        return "error"
    return "continue"


# ==============================================================================
# BUILD LANGGRAPH WORKFLOW
# ==============================================================================

def build_graph() -> StateGraph:
    """
    Bangun LangGraph StateGraph untuk pipeline YouTube Summarizer.
    
    Alur graph:
    fetch_transcript → chunk_transcript → generate_summary 
        → extract_key_points → generate_study_notes → END
    """
    # Inisialisasi graph dengan state schema
    graph = StateGraph(VideoState)
    
    # ── Tambahkan nodes ────────────────────────────────────────────────────────
    graph.add_node("fetch_transcript",    fetch_transcript_node)
    graph.add_node("chunk_transcript",    chunk_transcript_node)
    graph.add_node("generate_summary",    generate_summary_node)
    graph.add_node("extract_key_points",  extract_key_points_node)
    graph.add_node("generate_study_notes",generate_study_notes_node)
    
    # ── Set entry point ────────────────────────────────────────────────────────
    graph.set_entry_point("fetch_transcript")
    
    # ── Tambahkan edges (alur) ─────────────────────────────────────────────────
    # Setelah fetch_transcript: cek error dulu
    graph.add_conditional_edges(
        "fetch_transcript",
        check_error,
        {
            "continue": "chunk_transcript",
            "error": END,
        }
    )
    
    # Lanjut normal pipeline
    graph.add_edge("chunk_transcript",    "generate_summary")
    graph.add_edge("generate_summary",    "extract_key_points")
    graph.add_edge("extract_key_points",  "generate_study_notes")
    graph.add_edge("generate_study_notes", END)
    
    return graph.compile()


# ==============================================================================
# MAIN FUNCTION: Run Pipeline
# ==============================================================================

@traceable(name="youtube_summarizer_pipeline")  # LangSmith: trace seluruh pipeline
def summarize_youtube_video(video_url: str) -> dict:
    """
    Fungsi utama untuk meringkas video YouTube.
    
    Args:
        video_url: URL video YouTube yang ingin diproses
        
    Returns:
        dict berisi summary, key_points, study_notes, dan metadata
    """
    print("\n" + "="*60)
    print("🎬 YOUTUBE VIDEO SUMMARIZER")
    print("="*60)
    print(f"🔗 URL: {video_url}")
    print("="*60 + "\n")
    
    # Build dan jalankan graph
    app = build_graph()
    
    # Initial state
    initial_state: VideoState = {
        "video_url": video_url,
        "video_id": "",
        "transcript_raw": "",
        "transcript_chunks": [],
        "summary": "",
        "key_points": "",
        "study_notes": "",
        "error": None,
        "metadata": {}
    }
    
    # Jalankan pipeline LangGraph
    final_state = app.invoke(initial_state)
    
    if final_state.get("error"):
        print(f"\n❌ Pipeline selesai dengan error: {final_state['error']}")
        return {"error": final_state["error"]}
    
    # Format hasil output
    result = {
        "metadata": final_state["metadata"],
        "summary": final_state["summary"],
        "key_points": final_state["key_points"],
        "study_notes": final_state["study_notes"],
    }
    
    print("\n" + "="*60)
    print("✅ PIPELINE SELESAI!")
    print("="*60)
    
    return result


# ==============================================================================
# DISPLAY RESULTS
# ==============================================================================

def display_results(result: dict):
    """Tampilkan hasil dengan format yang rapi di terminal."""
    
    if "error" in result:
        print(f"\n❌ Error: {result['error']}")
        return
    
    meta = result.get("metadata", {})
    
    print("\n" + "="*60)
    print("📊 METADATA VIDEO")
    print("="*60)
    print(f"  Video ID    : {meta.get('video_id', '-')}")
    print(f"  Durasi      : {meta.get('duration_minutes', '-')}")
    print(f"  Jumlah Kata : {meta.get('word_count', '-')}")
    print(f"  Chunks      : {meta.get('chunk_count', '-')}")
    
    print("\n" + "="*60)
    print("📝 RINGKASAN VIDEO")
    print("="*60)
    print(result["summary"])
    
    print("\n" + "="*60)
    print("💡 POIN-POIN PENTING")
    print("="*60)
    print(result["key_points"])
    
    print("\n" + "="*60)
    print("📚 CATATAN BELAJAR")
    print("="*60)
    print(result["study_notes"])


# ==============================================================================
# SAVE RESULTS TO FILE
# ==============================================================================

def save_results(result: dict, output_path: str = "outputs/hasil_ringkasan.txt"):
    """Simpan hasil ke file teks."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("YOUTUBE VIDEO SUMMARIZER - HASIL ANALISIS\n")
        f.write("=" * 60 + "\n\n")
        
        meta = result.get("metadata", {})
        f.write("METADATA VIDEO\n")
        f.write("-" * 40 + "\n")
        for k, v in meta.items():
            f.write(f"{k}: {v}\n")
        
        f.write("\n\nRINGKASAN VIDEO\n")
        f.write("-" * 40 + "\n")
        f.write(result.get("summary", "") + "\n")
        
        f.write("\n\nPOIN-POIN PENTING\n")
        f.write("-" * 40 + "\n")
        f.write(result.get("key_points", "") + "\n")
        
        f.write("\n\nCATATAN BELAJAR\n")
        f.write("-" * 40 + "\n")
        f.write(result.get("study_notes", "") + "\n")
    
    print(f"\n💾 Hasil disimpan ke: {output_path}")


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    import sys
    
    # Ambil URL dari argumen atau input manual
    if len(sys.argv) > 1:
        url = sys.argv[1]
    else:
        url = input("\n🔗 Masukkan URL YouTube: ").strip()
    
    # Jalankan pipeline
    result = summarize_youtube_video(url)
    
    # Tampilkan hasil
    display_results(result)
    
    # Simpan hasil
    if "error" not in result:
        save_results(result)
