"""Day 18: RAG Foundations - Vector DB for RetailMind.

Builds a searchable knowledge base from product catalog + policy/FAQ docs.
Chunks, embeds with sentence-transformers, stores in FAISS, tests semantic search.
"""

import csv
import json
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "fashion-product-images-small" / "styles.csv"
POLICY_DIR = ROOT / "data" / "policies"
STORE = ROOT / "models" / "day18_vector_store"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def chunk_text(text):
    """Split text into chunks using LangChain's recursive splitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_text(text)


def load_corpus():
    """Collect product metadata + policy docs into a list of text chunks."""
    chunks = []

    # Product catalog chunks (one per product row)
    if CATALOG.is_file():
        with CATALOG.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                text = (
                    f"Product {row.get('id')}: {row.get('productDisplayName')}. "
                    f"Category: {row.get('masterCategory')}, {row.get('subCategory')}. "
                    f"Type: {row.get('articleType')}. Color: {row.get('baseColour')}. "
                    f"Season: {row.get('season')}. Usage: {row.get('usage')}."
                )
                chunks.append({"text": text, "source": "catalog", "id": row.get("id")})

    # Policy/FAQ docs (chunked with LangChain splitter)
    if POLICY_DIR.is_dir():
        for path in POLICY_DIR.glob("*.txt"):
            for piece in chunk_text(path.read_text(encoding="utf-8")):
                chunks.append({"text": piece, "source": path.name, "id": None})

    # Fallback sample policies if none exist
    if not (POLICY_DIR.is_dir() and any(POLICY_DIR.glob("*.txt"))):
        sample = [
            "Returns: Unused items can be returned within 30 days with proof of purchase. "
            "Refunds are processed within 5-7 business days.",
            "Shipping: Standard delivery takes 3-5 business days. Express delivery takes 1-2 days. "
            "Free shipping on orders over $50.",
            "Support: Contact support for order issues, refunds, or account problems.",
        ]
        for s in sample:
            for piece in chunk_text(s):
                chunks.append({"text": piece, "source": "sample_policy", "id": None})

    return chunks


def main():
    corpus = load_corpus()
    print(f"Loaded {len(corpus)} chunks")

    # Embed all chunks
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in corpus]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print(f"Index size: {index.ntotal} vectors, dim={dim}")

    # Persist index + metadata
    STORE.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(STORE / "index.faiss"))
    (STORE / "metadata.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved vector store to {STORE}")

    # Test semantic search
    queries = [
        "blue casual shirt",
        "return policy",
        "how long does shipping take",
    ]
    for q in queries:
        q_emb = model.encode([q], convert_to_numpy=True).astype("float32")
        distances, indices = index.search(q_emb, k=3)
        print(f"\nQuery: {q}")
        for dist, idx in zip(distances[0], indices[0]):
            print(f"  [{dist:.3f}] {corpus[idx]['text'][:120]}")


if __name__ == "__main__":
    main()
