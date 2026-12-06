"""Day 19: RAG Pipeline - Grounded Q&A for RetailMind.

Retrieves relevant chunks from the Day-18 FAISS store and generates
grounded answers with a Gemini LLM. Cites supporting passages.
"""

import json
import os
from pathlib import Path

import faiss
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "models" / "day18_vector_store"
load_dotenv(ROOT / ".env")

# Embedding model must match Day 18
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


class STEmbeddings:
    """Thin wrapper so sentence-transformers works as a LangChain embedding."""

    def embed_documents(self, texts):
        return EMBED_MODEL.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text):
        return EMBED_MODEL.encode([text], convert_to_numpy=True)[0].tolist()

    def __call__(self, text):
        return self.embed_query(text)


def load_vector_store():
    """Load the Day-18 FAISS index + metadata into a LangChain vectorstore."""
    index = faiss.read_index(str(STORE / "index.faiss"))
    metadata = json.loads((STORE / "metadata.json").read_text(encoding="utf-8"))

    docs = [Document(page_content=m["text"], metadata={"source": m["source"], "id": m["id"]}) for m in metadata]
    # Rebuild vectors from stored texts to keep LangChain in sync
    embeddings = STEmbeddings()
    vs = LCFAISS.from_documents(docs, embeddings)
    # Swap in the persisted index
    vs.index = index
    return vs


def build_rag_chain():
    vs = load_vector_store()
    retriever = vs.as_retriever(search_kwargs={"k": 3})

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env or environment before running.")
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2, google_api_key=api_key)

    prompt = ChatPromptTemplate.from_template(
        "You are a helpful retail assistant. Answer ONLY using the context below. "
        "If the answer is not in the context, say you don't know. Cite sources.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    def format_docs(docs):
        return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def main():
    chain, retriever = build_rag_chain()

    questions = [
        "What is the return policy?",
        "How long does shipping take?",
        "Find a blue casual shirt.",
        "What is the refund processing time?",
    ]
    results = []
    for q in questions:
        print(f"\nQ: {q}")
        docs = retriever.invoke(q)
        answer = chain.invoke(q)
        print(f"A: {answer}")
        print("Sources:")
        for d in docs:
            print(f"  - [{d.metadata['source']}] {d.page_content[:100]}")
        results.append({
            "question": q,
            "answer": answer,
            "sources": [{"source": d.metadata["source"], "text": d.page_content} for d in docs],
        })

    out_dir = ROOT / "outputs" / "day19"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_answers.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved answers to {out_dir / 'rag_answers.json'}")


if __name__ == "__main__":
    main()
