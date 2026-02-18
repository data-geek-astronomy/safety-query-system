"""ChromaDB vector store operations."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import chromadb

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None

COLLECTION_NAME = "safety_documents"


# ── Client / collection ───────────────────────────────────────────────────────

def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        Path(config.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    return _client


def get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── Write operations ──────────────────────────────────────────────────────────

def add_chunks(
    doc_id: str,
    chunks: list[str],
    embeddings: list[list[float]],
    filename: str,
    category: str,
) -> None:
    coll = get_collection()
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "category": category, "chunk_index": i}
        for i in range(len(chunks))
    ]
    batch = 100
    for i in range(0, len(chunks), batch):
        coll.add(
            ids=ids[i : i + batch],
            embeddings=embeddings[i : i + batch],
            documents=chunks[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )


def delete_document_chunks(doc_id: str) -> None:
    coll = get_collection()
    results = coll.get(where={"doc_id": doc_id})
    if results["ids"]:
        coll.delete(ids=results["ids"])


# ── Read operations ───────────────────────────────────────────────────────────

def query_similar(
    query_embedding: list[float],
    n_results: int = 10,
    category: str = None,
) -> list[dict]:
    coll = get_collection()
    total = coll.count()
    if total == 0:
        return []

    where = {"category": category} if category else None
    n = min(n_results, total)

    res = coll.query(
        query_embeddings=[query_embedding],
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    items = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        items.append(
            {
                "text": doc,
                "metadata": meta,
                "score": 1.0 - dist,  # cosine distance → similarity
            }
        )
    return items


def get_all_categories() -> list[str]:
    coll = get_collection()
    if coll.count() == 0:
        return []
    results = coll.get(include=["metadatas"])
    cats = {m.get("category", "General") for m in results["metadatas"]}
    return sorted(cats)


def get_collection_stats() -> dict:
    coll = get_collection()
    return {"total_chunks": coll.count(), "name": coll.name}
