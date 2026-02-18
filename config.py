import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# ── Gemini ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY       = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL         = "gemini-2.0-flash"
EMBEDDING_MODEL      = "models/gemini-embedding-001"

# ── Storage paths ────────────────────────────────────────────────────────────
CHROMA_DB_PATH  = str(BASE_DIR / "chroma_db")
SQLITE_DB_PATH  = str(BASE_DIR / "data" / "safety_system.db")
UPLOAD_DIR      = str(BASE_DIR / "data" / "documents")
SAMPLE_DOCS_DIR = str(BASE_DIR / "data" / "sample_docs")

# ── Document chunking ─────────────────────────────────────────────────────────
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150

# ── Search ────────────────────────────────────────────────────────────────────
TOP_K          = 5
BM25_WEIGHT    = 0.3
VECTOR_WEIGHT  = 0.7

# ── Supported file types ──────────────────────────────────────────────────────
SUPPORTED_TYPES = ["pdf", "docx", "txt"]
