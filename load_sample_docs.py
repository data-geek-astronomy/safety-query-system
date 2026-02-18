"""
Quick-start script: indexes all sample safety documents into ChromaDB.
Run once after setting up your Gemini API key.

Usage:
    python load_sample_docs.py --api-key YOUR_GEMINI_KEY
    # or set GEMINI_API_KEY in .env and run:
    python load_sample_docs.py
"""
import sys
import uuid
import argparse
from pathlib import Path

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config
from src import database, document_processor, embeddings, vector_store


def main(api_key: str | None = None):
    key = api_key or config.GEMINI_API_KEY
    if not key:
        print("ERROR: Provide a Gemini API key via --api-key or GEMINI_API_KEY in .env")
        sys.exit(1)

    embeddings.init_gemini(key)
    database.init_db()

    sample_dir = Path(config.SAMPLE_DOCS_DIR)
    if not sample_dir.exists():
        print(f"Sample docs directory not found: {sample_dir}")
        sys.exit(1)

    doc_files = list(sample_dir.glob("*.txt")) + list(sample_dir.glob("*.pdf")) + list(sample_dir.glob("*.docx"))
    if not doc_files:
        print("No sample documents found.")
        sys.exit(0)

    print(f"\nFound {len(doc_files)} sample document(s). Indexing...\n")

    for filepath in doc_files:
        doc_id = str(uuid.uuid4())
        filename = filepath.name

        # Determine category from filename
        category_map = {
            "evacuation": "Emergency Procedures",
            "chemical": "Chemical Safety",
            "ppe": "Personal Protective Equipment",
            "lockout": "Energy Control",
            "incident": "Incident Management",
        }
        category = next(
            (v for k, v in category_map.items() if k in filename.lower()),
            "General Safety"
        )

        print(f"  Processing: {filename} → Category: {category}")

        try:
            # Save to upload dir
            Path(config.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
            dest = Path(config.UPLOAD_DIR) / f"{doc_id}_{filename}"
            dest.write_bytes(filepath.read_bytes())

            # Add to DB
            database.add_document(
                filename=filename,
                filepath=str(dest),
                category=category,
                file_size=filepath.stat().st_size,
                doc_id=doc_id,
            )

            # Chunk
            chunks, _ = document_processor.process_document(
                str(dest),
                chunk_size=config.CHUNK_SIZE,
                overlap=config.CHUNK_OVERLAP,
            )
            print(f"    Chunks: {len(chunks)}")

            # Embed
            print(f"    Embedding {len(chunks)} chunks (this may take a moment)...")
            embs = embeddings.get_embeddings_batch(chunks)

            # Index
            vector_store.add_chunks(doc_id, chunks, embs, filename, category)
            database.update_document_status(doc_id, "indexed", len(chunks))

            print(f"    ✅ Indexed successfully!\n")

        except Exception as exc:
            print(f"    ❌ Error: {exc}\n")
            database.update_document_status(doc_id, "error")

    stats = vector_store.get_collection_stats()
    print(f"Done! ChromaDB now contains {stats['total_chunks']} total chunks.")
    print("\nRun the app with:  streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load sample safety documents")
    parser.add_argument("--api-key", help="Google Gemini API key")
    args = parser.parse_args()
    main(api_key=args.api_key)
