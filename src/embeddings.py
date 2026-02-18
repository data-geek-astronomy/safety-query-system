"""Google Gemini embedding wrapper (google.genai SDK)."""
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import google.genai as genai
from google.genai import types

_client: genai.Client | None = None


def init_gemini(api_key: str = None) -> None:
    global _client
    key = api_key or config.GEMINI_API_KEY
    if not key:
        raise ValueError("Gemini API key is required. Set GEMINI_API_KEY in .env or pass it directly.")
    _client = genai.Client(api_key=key)


def _ensure_init() -> None:
    if _client is None:
        init_gemini()


# ── Single embedding ──────────────────────────────────────────────────────────

def get_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    _ensure_init()
    result = _client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return result.embeddings[0].values


def get_query_embedding(query: str) -> list[float]:
    return get_embedding(query, task_type="RETRIEVAL_QUERY")


# ── Batch embeddings ──────────────────────────────────────────────────────────

def get_embeddings_batch(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 10,
    sleep_between_batches: float = 0.5,
) -> list[list[float]]:
    """Embeds texts in batches with a small sleep to respect rate limits."""
    _ensure_init()
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for text in batch:
            embeddings.append(get_embedding(text, task_type))
        if i + batch_size < len(texts):
            time.sleep(sleep_between_batches)
    return embeddings
