"""Pipeline steps 5-6: indexing & storage, retrieval."""
import os

import chromadb

from embeddings import embed_query

TOP_K = 4
CHROMA_PATH = os.getenv(
    "CHROMA_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
)
COLLECTION_NAME = "legalmind_corpus"

# Persistent store: the index survives restarts and is not rebuilt each time.
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},  # HNSW index, cosine distance
)


# ─────────────────────────────────────────────────────────────
# Step 5 — Indexing & storage
# ─────────────────────────────────────────────────────────────
def store(chunks: list[dict]) -> None:
    """Step 5: index the chunk vectors in ChromaDB with their metadata.
    upsert keeps re-indexing the same document idempotent."""
    if not chunks:
        return
    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=[c["embedding"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "source": c["source"],
                "page_number": c["page_number"],
                "chunk_number": c["chunk_number"],
                # what the chunks were built from (file content + pipeline code)
                "fingerprint": c.get("fingerprint", ""),
                "origin": c.get("origin", "corpus"),  # corpus folder or UI upload
            }
            for c in chunks
        ],
    )


def stored_fingerprint(source: str) -> str | None:
    """Fingerprint the stored chunks of a document were built from, None if absent."""
    found = collection.get(where={"source": source}, limit=1, include=["metadatas"])
    if not found["ids"]:
        return None
    return found["metadatas"][0].get("fingerprint", "")


def delete_document(source: str) -> None:
    """Remove every chunk of a document (before re-indexing it, or when it is gone)."""
    collection.delete(where={"source": source})


def sources_with_origin(origin: str) -> set[str]:
    """Names of the indexed documents that came from the corpus folder or an upload."""
    metadatas = collection.get(where={"origin": origin}, include=["metadatas"])["metadatas"]
    return {m["source"] for m in metadatas}


def list_documents() -> list[dict]:
    """Documents present in the index, with their number of chunks and pages."""
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    docs: dict[str, dict] = {}
    for m in metadatas:
        d = docs.setdefault(m["source"], {"source": m["source"], "chunks": 0, "pages": set()})
        d["chunks"] += 1
        d["pages"].add(m["page_number"])
    return [
        {"source": d["source"], "chunks": d["chunks"], "pages_with_chunks": len(d["pages"])}
        for d in sorted(docs.values(), key=lambda d: d["source"])
    ]


def index_stats() -> dict:
    """Number of indexed vectors, their dimension and the index type."""
    sample = collection.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["ids"]) else None
    return {
        "vector_store": "ChromaDB (persistent)",
        "collection": COLLECTION_NAME,
        "index_type": "HNSW",
        "distance": "cosine",
        "vectors": collection.count(),
        "dimension": dim,
    }


# ─────────────────────────────────────────────────────────────
# Step 6 — Retrieval
# ─────────────────────────────────────────────────────────────
def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Step 6: vectorize the question and return the Top-k closest chunks,
    best first, each with its source, page and similarity score."""
    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "rank": rank,
            "text": text,
            "source": meta["source"],
            "page_number": meta["page_number"],
            "chunk_number": meta["chunk_number"],
            "similarity": round(1 - distance, 4),
        }
        for rank, (text, meta, distance) in enumerate(
            zip(results["documents"][0], results["metadatas"][0], results["distances"][0]), start=1
        )
    ]
