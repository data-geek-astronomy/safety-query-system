"""RAG pipeline – retrieval + Gemini generation (google.genai SDK)."""
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src import hybrid_search, embeddings

import google.genai as genai
from google.genai import types

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert Safety Procedures Assistant for an industrial/operations environment.
Your role is to help workers and managers quickly find accurate, reliable information
from official safety documentation.

RULES:
- Answer ONLY from the provided context. Do NOT invent facts or procedures.
- Always cite the source document name(s) you used.
- If the context lacks sufficient information, say so clearly.
- Prioritise safety-critical details and warnings.
- For multi-step procedures, use numbered lists.
- Be concise but thorough.

CONTEXT FROM SAFETY DOCUMENTS:
{context}

QUESTION: {query}

Provide your response with:
1. A direct, clear answer
2. Step-by-step procedures (if applicable)
3. Source document references
4. Any critical safety warnings or notes
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        parts.append(
            f"[Source {i}] {meta.get('filename', 'Unknown')} "
            f"(Category: {meta.get('category', 'General')})\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)


def _extract_sources(results: list[dict]) -> list[dict]:
    seen: set[str] = set()
    sources: list[dict] = []
    for r in results:
        meta = r.get("metadata", {})
        fname = meta.get("filename", "Unknown")
        if fname not in seen:
            seen.add(fname)
            sources.append(
                {
                    "filename": fname,
                    "category": meta.get("category", "General"),
                    "doc_id": meta.get("doc_id", ""),
                }
            )
    return sources


# ── Public API ────────────────────────────────────────────────────────────────

def query_rag(
    query: str,
    top_k: int = 5,
    category: str = None,
) -> dict:
    """
    Full RAG pipeline.

    Returns:
        {
            response       : str,
            sources        : list[dict],
            search_results : list[dict],
            response_time  : float,
        }
    """
    t0 = time.time()

    # Retrieve
    results = hybrid_search.hybrid_search(query, top_k=top_k, category=category)

    if not results:
        return {
            "response": (
                "I couldn't find relevant information in the safety documents. "
                "Please ensure documents have been uploaded and indexed."
            ),
            "sources": [],
            "search_results": [],
            "response_time": time.time() - t0,
        }

    # Build prompt
    context = _format_context(results)
    prompt = _SYSTEM_PROMPT.format(context=context, query=query)

    # Generate
    client = embeddings._client
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=2048,
        ),
    )

    return {
        "response": response.text,
        "sources": _extract_sources(results),
        "search_results": results,
        "response_time": time.time() - t0,
    }
