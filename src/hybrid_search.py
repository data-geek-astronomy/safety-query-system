"""
Hybrid search: semantic (ChromaDB) + keyword (BM25) fused with
Reciprocal Rank Fusion (RRF).
"""
from pathlib import Path
import sys

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src import embeddings, vector_store


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _chunk_key(item: dict) -> str:
    """Stable key for deduplication – use doc_id + chunk_index."""
    meta = item.get("metadata", {})
    return f"{meta.get('doc_id', '')}_{meta.get('chunk_index', item['text'][:80])}"


# ── BM25 ──────────────────────────────────────────────────────────────────────

def bm25_search(query: str, corpus: list[dict], top_k: int = 10) -> list[dict]:
    if not corpus:
        return []
    tokenized = [_tokenize(c["text"]) for c in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(_tokenize(query))
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [
        {**corpus[i], "bm25_score": float(scores[i])}
        for i in top_idx
        if scores[i] > 0
    ]


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def _rrf(
    vector_results: list[dict],
    bm25_results: list[dict],
    k: int = 60,
) -> list[dict]:
    scores: dict[str, dict] = {}

    for rank, item in enumerate(vector_results):
        key = _chunk_key(item)
        if key not in scores:
            scores[key] = {"item": item, "rrf": 0.0}
        scores[key]["rrf"] += config.VECTOR_WEIGHT / (k + rank + 1)

    for rank, item in enumerate(bm25_results):
        key = _chunk_key(item)
        if key not in scores:
            scores[key] = {"item": item, "rrf": 0.0}
        scores[key]["rrf"] += config.BM25_WEIGHT / (k + rank + 1)

    ranked = sorted(scores.values(), key=lambda x: x["rrf"], reverse=True)
    return [{**e["item"], "rrf_score": e["rrf"]} for e in ranked]


# ── Public API ────────────────────────────────────────────────────────────────

def hybrid_search(
    query: str,
    top_k: int = 5,
    category: str = None,
) -> list[dict]:
    """
    Returns up to `top_k` chunks ranked by hybrid RRF score.
    """
    # 1. Vector search for candidates
    q_emb = embeddings.get_query_embedding(query)
    vec_results = vector_store.query_similar(q_emb, n_results=top_k * 3, category=category)

    if not vec_results:
        return []

    # 2. BM25 re-rank over the candidate pool
    bm25_results = bm25_search(query, vec_results, top_k=top_k * 3)

    # 3. Fuse and return
    combined = _rrf(vec_results, bm25_results)
    return combined[:top_k]
