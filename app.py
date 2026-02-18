"""
Safety Procedures Query System
Streamlit front-end for the Gemini-powered RAG pipeline.
"""
import sys
import uuid
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

import config
from src import database, document_processor, embeddings, vector_store, rag_pipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Safety Query System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #2d6a9f 100%);
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 24px;
        color: white;
        text-align: center;
    }
    .main-header h1 { margin: 0; font-size: 2rem; }
    .main-header p  { margin: 6px 0 0; opacity: 0.85; }

    .answer-box {
        background: #f8fafc;
        padding: 20px 24px;
        border-radius: 10px;
        border-left: 4px solid #2d6a9f;
        margin: 10px 0;
        line-height: 1.7;
    }
    .source-tag {
        display: inline-block;
        background: #e8f1fb;
        color: #1a3a5c;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.82em;
        margin: 3px 3px 3px 0;
        border: 1px solid #c3d9f0;
    }
    .metric-pill {
        font-size: 0.78em;
        color: #666;
        margin-top: 6px;
    }
    div[data-testid="stButton"] button {
        background-color: #2d6a9f;
        color: white;
        border: none;
        border-radius: 6px;
    }
    div[data-testid="stButton"] button:hover { background-color: #1a3a5c; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Initialisation ────────────────────────────────────────────────────────────

def _init():
    Path(config.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
    database.init_db()


_init()


# ── Session helpers ───────────────────────────────────────────────────────────

def _api_key() -> str:
    return st.session_state.get("api_key", "") or config.GEMINI_API_KEY


def _key_ok() -> bool:
    k = _api_key()
    return bool(k and len(k) > 10)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 🛡️ Safety Query System")
    st.markdown("---")

    with st.expander("⚙️ API Configuration", expanded=not _key_ok()):
        api_input = st.text_input(
            "Google Gemini API Key",
            value=st.session_state.get("api_key", config.GEMINI_API_KEY),
            type="password",
            placeholder="AIza...",
            help="Get a free key at https://aistudio.google.com",
        )
        if api_input:
            st.session_state["api_key"] = api_input
            embeddings.init_gemini(api_input)

    if _key_ok():
        st.success("✅ API key configured")
    else:
        st.warning("⚠️ Add your Gemini API key above")

    st.markdown("---")

    # Live stats
    try:
        stats = database.get_stats()
        st.markdown("### 📊 System Stats")
        c1, c2 = st.columns(2)
        c1.metric("Docs", stats["doc_count"])
        c2.metric("Chunks", stats["chunk_count"])
        c1.metric("Queries", stats["query_count"])
        if stats["avg_response_time"]:
            c2.metric("Avg RT", f"{stats['avg_response_time']:.1f}s")
    except Exception:
        pass

    st.markdown("---")
    st.caption("Powered by Google Gemini  \nChromaDB · BM25 · RRF Hybrid Search")


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown(
    """
<div class="main-header">
    <h1>🛡️ Safety Procedures Query System</h1>
    <p>Natural language search across Operations &amp; Safety documentation · Hybrid RAG · Gemini AI</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_query, tab_docs, tab_analytics, tab_about = st.tabs(
    ["🔍 Query", "📤 Documents", "📊 Analytics", "ℹ️ About"]
)


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 – QUERY
# ════════════════════════════════════════════════════════════════════════════

with tab_query:
    if not _key_ok():
        st.warning("Please add your Gemini API key in the sidebar to start querying.")
        st.stop()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Apply example query before the widget is instantiated
    if "query_prefill" in st.session_state:
        st.session_state["query_input"] = st.session_state.pop("query_prefill")

    # ── Query controls ────────────────────────────────────────────────────
    col_q, col_cat, col_k = st.columns([4, 2, 1])
    with col_q:
        query = st.text_input(
            "Ask a question about safety procedures:",
            placeholder="e.g. What PPE is required for confined space entry?",
            key="query_input",
            label_visibility="collapsed",
        )
    with col_cat:
        cats = ["All Categories"] + vector_store.get_all_categories()
        sel_cat = st.selectbox("Category", cats, label_visibility="collapsed")
    with col_k:
        top_k = st.number_input("Top K", min_value=1, max_value=15, value=5, label_visibility="collapsed")

    search_btn = st.button("🔍 Search", type="primary")

    # ── Search execution ──────────────────────────────────────────────────
    if search_btn and query.strip():
        embeddings.init_gemini(_api_key())
        cat_filter = None if sel_cat == "All Categories" else sel_cat

        with st.spinner("Searching documents and generating answer…"):
            try:
                result = rag_pipeline.query_rag(query.strip(), top_k=top_k, category=cat_filter)

                database.save_query(
                    query=query,
                    response=result["response"],
                    sources=result["sources"],
                    category_filter=cat_filter or "All",
                    response_time=result["response_time"],
                )

                st.session_state.chat_history.append(
                    {
                        "query": query,
                        "result": result,
                        "ts": datetime.now().strftime("%H:%M:%S"),
                    }
                )
            except Exception as exc:
                st.error(f"Error: {exc}")

    # ── Results ───────────────────────────────────────────────────────────
    if st.session_state.chat_history:
        col_clr, _ = st.columns([1, 5])
        if col_clr.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.rerun()

        for chat in reversed(st.session_state.chat_history):
            res = chat["result"]
            st.markdown(f"**🙋 Question** *(at {chat['ts']})*")
            st.info(chat["query"])

            st.markdown("**🤖 Answer**")
            st.markdown(
                f'<div class="answer-box">{res["response"]}</div>',
                unsafe_allow_html=True,
            )

            if res["sources"]:
                st.markdown("**📚 Sources**")
                src_html = " ".join(
                    f'<span class="source-tag">📄 {s["filename"]} ({s["category"]})</span>'
                    for s in res["sources"]
                )
                st.markdown(src_html, unsafe_allow_html=True)

            cm1, cm2 = st.columns(2)
            cm1.caption(f"⏱️ {res['response_time']:.2f}s  ·  📊 {len(res['search_results'])} chunks retrieved")

            with st.expander("🔎 View retrieved context"):
                for i, chunk in enumerate(res["search_results"][:5], 1):
                    meta = chunk.get("metadata", {})
                    st.markdown(f"**Chunk {i}** — {meta.get('filename', '?')} (chunk #{meta.get('chunk_index', '?')})")
                    preview = chunk["text"]
                    st.text(preview[:600] + ("…" if len(preview) > 600 else ""))
                    st.markdown("---")

            st.divider()

    else:
        # Welcome / example queries
        st.markdown("### 💡 Try these example queries")
        examples = [
            "What are the emergency evacuation procedures?",
            "How should chemical spills be handled?",
            "What PPE is required for confined space entry?",
            "Explain lockout/tagout (LOTO) procedures.",
            "How do I report a workplace incident?",
            "What are the fire safety protocols?",
            "What is the procedure for working at heights?",
            "How to handle hazardous material storage?",
        ]
        c1, c2 = st.columns(2)
        for i, ex in enumerate(examples):
            col = c1 if i % 2 == 0 else c2
            if col.button(f"📋 {ex}", key=f"ex_{i}", use_container_width=True):
                st.session_state["query_prefill"] = ex
                st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 – DOCUMENTS
# ════════════════════════════════════════════════════════════════════════════

with tab_docs:
    st.markdown("## 📤 Document Management")
    upload_col, list_col = st.columns([1, 1], gap="large")

    # ── Upload panel ──────────────────────────────────────────────────────
    with upload_col:
        st.markdown("### Upload New Documents")
        uploaded = st.file_uploader(
            "Drag & drop or browse",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        category = st.text_input(
            "Category label",
            value="General Safety",
            placeholder="e.g. Fire Safety, Chemical Handling…",
        )

        if uploaded and st.button("📥 Index Documents", type="primary", use_container_width=True):
            if not _key_ok():
                st.error("Please configure your Gemini API key first.")
            else:
                embeddings.init_gemini(_api_key())
                prog = st.progress(0)
                status = st.empty()
                ok = 0

                for idx, f in enumerate(uploaded):
                    prog.progress(idx / len(uploaded))
                    status.info(f"Processing **{f.name}**…")
                    doc_id = str(uuid.uuid4())
                    save_path = Path(config.UPLOAD_DIR) / f"{doc_id}_{f.name}"

                    try:
                        save_path.write_bytes(f.getbuffer())
                        database.add_document(
                            filename=f.name,
                            filepath=str(save_path),
                            category=category,
                            file_size=f.size,
                            doc_id=doc_id,
                        )

                        status.info(f"Chunking **{f.name}**…")
                        chunks, _ = document_processor.process_document(
                            str(save_path),
                            chunk_size=config.CHUNK_SIZE,
                            overlap=config.CHUNK_OVERLAP,
                        )
                        if not chunks:
                            database.update_document_status(doc_id, "error")
                            st.warning(f"No content extracted from {f.name}")
                            continue

                        status.info(f"Embedding {len(chunks)} chunks from **{f.name}**…")
                        embs = embeddings.get_embeddings_batch(chunks)

                        status.info(f"Indexing **{f.name}** into ChromaDB…")
                        vector_store.add_chunks(doc_id, chunks, embs, f.name, category)
                        database.update_document_status(doc_id, "indexed", len(chunks))
                        ok += 1

                    except Exception as exc:
                        st.error(f"Error processing {f.name}: {exc}")
                        database.update_document_status(doc_id, "error")

                prog.progress(1.0)
                status.empty()
                st.success(f"✅ Indexed {ok}/{len(uploaded)} document(s) successfully!")
                st.rerun()

        st.markdown("---")
        st.markdown(
            """
**Getting started:**
1. Enter your Gemini API key in the sidebar
2. Upload PDF / DOCX / TXT safety documents
3. Set a category for easy filtering
4. Click **Index Documents**
5. Go to **Query** tab to ask questions
"""
        )

    # ── Document list ─────────────────────────────────────────────────────
    with list_col:
        st.markdown("### Indexed Documents")
        docs = database.get_all_documents()

        if docs:
            status_filter = st.selectbox("Filter", ["All", "indexed", "processing", "error"])
            shown = docs if status_filter == "All" else [d for d in docs if d["status"] == status_filter]
            st.caption(f"{len(shown)} document(s)")

            for doc in shown:
                icon = {"indexed": "✅", "processing": "⏳", "error": "❌"}.get(doc["status"], "❓")
                with st.container():
                    da, db_ = st.columns([4, 1])
                    with da:
                        st.markdown(f"{icon} **{doc['filename']}**")
                        st.caption(
                            f"Category: {doc['category']}  ·  "
                            f"Chunks: {doc['chunk_count']}  ·  "
                            f"Uploaded: {doc['upload_date'][:10]}"
                        )
                    with db_:
                        if st.button("🗑️", key=f"del_{doc['doc_id']}", help="Delete"):
                            vector_store.delete_document_chunks(doc["doc_id"])
                            database.delete_document(doc["doc_id"])
                            fp = Path(doc["filepath"])
                            if fp.exists():
                                fp.unlink()
                            st.rerun()
                    st.markdown("---")
        else:
            st.info("No documents uploaded yet. Upload your safety documents to get started!")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 – ANALYTICS
# ════════════════════════════════════════════════════════════════════════════

with tab_analytics:
    st.markdown("## 📊 Analytics Dashboard")

    stats = database.get_stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📄 Documents", stats["doc_count"])
    m2.metric("🔢 Chunks", stats["chunk_count"])
    m3.metric("🔍 Queries", stats["query_count"])
    m4.metric("⚡ Avg Response", f"{stats['avg_response_time']:.2f}s" if stats["avg_response_time"] else "N/A")

    st.markdown("---")

    history = database.get_query_history(limit=200)

    if history:
        df = pd.DataFrame(history)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        gc1, gc2 = st.columns(2)

        with gc1:
            fig = px.line(
                df.sort_values("timestamp"),
                x="timestamp",
                y="response_time",
                title="Response Time Over Time (seconds)",
                labels={"response_time": "Seconds", "timestamp": "Time"},
            )
            fig.update_traces(line_color="#2d6a9f")
            fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)

        with gc2:
            cat_counts = df["category_filter"].fillna("All").value_counts()
            fig2 = px.pie(
                values=cat_counts.values,
                names=cat_counts.index,
                title="Queries by Category Filter",
            )
            fig2.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Recent Queries")
        recent = df[["timestamp", "query", "response_time", "category_filter"]].head(20).copy()
        recent.columns = ["Timestamp", "Query", "Response Time (s)", "Category"]
        recent["Timestamp"] = recent["Timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        recent["Response Time (s)"] = recent["Response Time (s)"].round(2)
        recent["Query"] = recent["Query"].str[:100]
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("No query history yet. Start searching to see analytics!")

    # Document category distribution
    docs = database.get_all_documents()
    if docs:
        st.markdown("### Document Distribution by Category")
        ddf = pd.DataFrame(docs)
        ddf = ddf[ddf["status"] == "indexed"]
        if not ddf.empty:
            cat_dist = ddf.groupby("category").size().reset_index(name="count")
            fig3 = px.bar(cat_dist, x="category", y="count", color="category",
                          title="Indexed Documents per Category")
            fig3.update_layout(margin=dict(l=0, r=0, t=40, b=0), showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 – ABOUT
# ════════════════════════════════════════════════════════════════════════════

with tab_about:
    st.markdown("## ℹ️ About")

    try:
        vs_stats = vector_store.get_collection_stats()
        st.success(f"Vector store healthy — {vs_stats['total_chunks']:,} chunks indexed in ChromaDB.")
    except Exception as e:
        st.warning(f"Vector store status: {e}")

    st.markdown(
        """
### Safety Procedures Query System

A production-grade **Retrieval Augmented Generation (RAG)** system that lets employees query
10,000+ Operations & Safety documents using plain English — delivering cited, accurate answers in seconds.

---

#### Architecture

| Layer | Technology |
|---|---|
| LLM (generation) | Google Gemini 1.5 Flash |
| Embeddings | Google Embedding-001 (768-dim) |
| Vector store | ChromaDB (cosine similarity, persistent) |
| Keyword search | BM25 Okapi (`rank-bm25`) |
| Fusion strategy | Reciprocal Rank Fusion (RRF) |
| Metadata / history | SQLite |
| Frontend | Streamlit |

---

#### How It Works

1. **Ingest** — Upload PDF, DOCX, or TXT safety documents
2. **Chunk** — Documents split into 800-token overlapping chunks (150-token overlap)
3. **Embed** — Each chunk embedded with Google's `embedding-001` model
4. **Index** — Embeddings stored in ChromaDB for fast cosine-similarity search
5. **Hybrid Search** — At query time, both semantic vector search **and** BM25 keyword search run in parallel
6. **RRF Fusion** — Results fused with Reciprocal Rank Fusion (70% vector weight, 30% BM25)
7. **Generate** — Top chunks injected into a safety-focused prompt; Gemini generates a cited answer
8. **Track** — Every query logged to SQLite for analytics

---

#### Key Features

- **Hybrid search** — semantic + keyword precision for maximum recall
- **Category filtering** — scope queries to specific document types
- **Source citations** — every answer references the source document
- **Query analytics** — response-time charts, category breakdown, query history
- **Multi-format ingestion** — PDF, DOCX, TXT
- **Fully local storage** — ChromaDB and SQLite persist on disk; no external cloud required
"""
    )
