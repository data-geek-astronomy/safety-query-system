# Safety Query System

Answers safety procedure questions with hybrid search, ChromaDB, Gemini, and Streamlit.

**Status:** Working prototype | **Stack:** Python, Streamlit, ChromaDB | **Run:** `streamlit run app.py`

The app indexes safety documents in PDF, DOCX, and TXT form, then answers questions with hybrid search that fuses BM25 keyword results with ChromaDB vector results. Gemini provides embeddings and answer generation, and answers cite the source documents used. Five sample safety documents ship in the repo for local setup.

## Project Structure

```
app.py                  Streamlit interface
config.py               Gemini, storage, chunking, and search settings
load_sample_docs.py     Indexes the sample safety documents
src/
  database.py           SQLite storage
  document_processor.py PDF, DOCX, and TXT parsing with chunking
  embeddings.py         Gemini embedding wrapper
  hybrid_search.py      BM25 and vector search with rank fusion
  rag_pipeline.py       Retrieval and Gemini answer generation
  vector_store.py       ChromaDB vector store
data/sample_docs/       Five sample safety documents
requirements.txt        Python dependencies
```

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
