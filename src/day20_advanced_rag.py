"""Day 20: Advanced RAG - Re-rank & Evaluate for RetailMind.

Hybrid retrieval (BM25 keyword + vector), cross-encoder re-ranking,
and a small Q&A evaluation set with simple metrics.
"""

import json
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "models" / "day18_vector_store"
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def load_corpus():
    index = faiss.read_index(str(STORE / "index.faiss"))
    metadata = json.loads((STORE / "metadata.json").read_text(encoding="utf-8"))
    texts = [m["text"] for m in metadata]
    return texts, metadata, index


def hybrid_retrieve(query, texts, metadata, index, k=10):
    # Vector search
    q_emb = EMBED_MODEL.encode([query], convert_to_numpy=True).astype("float32")
    _, vec_idx = index.search(q_emb, k)
    vec_results = [texts[i] for i in vec_idx[0]]

    # BM25 keyword search
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_idx = np.argsort(bm25_scores)[::-1][:k]
    bm25_results = [texts[i] for i in bm25_idx]

    # Merge unique
    merged = []
    seen = set()
    for t in vec_results + bm25_results:
        if t not in seen:
            seen.add(t)
            merged.append(t)
    return merged


def rerank(query, candidates, top_n=3):
    pairs = [[query, c] for c in candidates]
    scores = RERANKER.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_n]]


def evaluate(qa_pairs, texts, metadata, index):
    results = []
    for q, expected in qa_pairs:
        cands = hybrid_retrieve(q, texts, metadata, index, k=10)
        top = rerank(q, cands, top_n=3)
        # Simple metric: does expected keyword appear in retrieved top?
        hit = any(expected.lower() in t.lower() for t in top)
        results.append({"question": q, "expected": expected, "hit": hit, "top": top})
    hits = sum(r["hit"] for r in results)
    print(f"Retrieval hit rate: {hits}/{len(results)} = {hits/len(results):.2f}")
    return results


def main():
    texts, metadata, index = load_corpus()
    print(f"Loaded {len(texts)} chunks")

    qa_pairs = [
        ("What is the return policy?", "30 days"),
        ("How long does shipping take?", "3-5 business days"),
        ("Free shipping threshold?", "$50"),
    ]

    print("\n=== Evaluation ===")
    eval_results = evaluate(qa_pairs, texts, metadata, index)

    # Demo retrieval
    query = "return policy"
    cands = hybrid_retrieve(query, texts, metadata, index, k=10)
    top = rerank(query, cands, top_n=3)
    print(f"\nQuery: {query}")
    for t in top:
        print(f"  - {t[:120]}")

    out_dir = ROOT / "outputs" / "day20"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_results.json").write_text(
        json.dumps(eval_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved eval to {out_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
