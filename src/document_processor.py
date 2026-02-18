"""Document parsing and text chunking."""
import re
from pathlib import Path

import pdfplumber
from docx import Document


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_pdf(filepath: str) -> str:
    text = ""
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n\n"
    return text


def _extract_docx(filepath: str) -> str:
    doc = Document(filepath)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()
    extractors = {".pdf": _extract_pdf, ".docx": _extract_docx, ".txt": _extract_txt}
    fn = extractors.get(ext)
    if fn is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return fn(filepath)


# ── Cleaning ──────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Paragraph-aware chunker with sentence-level fallback for very long paragraphs.
    Returns chunks with a minimum length of 50 characters.
    """
    text = _clean(text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) > chunk_size and current:
            chunks.append(current.strip())
            tail = current[-overlap:] if len(current) > overlap else current
            current = tail + "\n\n" + para
        else:
            current = (current + "\n\n" + para) if current else para

    if current.strip():
        chunks.append(current.strip())

    # Break oversized chunks by sentence
    final: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size * 1.5:
            final.append(chunk)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", chunk)
        sub = ""
        for sent in sentences:
            if len(sub) + len(sent) > chunk_size and sub:
                final.append(sub.strip())
                sub = sub[-overlap:] + " " + sent
            else:
                sub = (sub + " " + sent).strip() if sub else sent
        if sub.strip():
            final.append(sub.strip())

    return [c for c in final if len(c) >= 50]


# ── Public API ────────────────────────────────────────────────────────────────

def process_document(filepath: str,
                     chunk_size: int = 800,
                     overlap: int = 150) -> tuple[list[str], str]:
    """
    Returns (chunks, full_text).
    """
    full_text = extract_text(filepath)
    chunks = chunk_text(full_text, chunk_size, overlap)
    return chunks, full_text
