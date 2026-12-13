"""Pipeline step 4: embeddings."""
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

# Loaded once and shared by indexing (chunks) and retrieval (questions),
# so both live in the same vector space.
model = SentenceTransformer(MODEL_NAME)
EMBEDDING_DIM = (
    getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
)()  # 384


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Step 4: add a normalized embedding to every chunk (batched)."""
    vectors = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
    )
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()
    return chunks


def embed_query(question: str) -> list[float]:
    """Step 6a: vectorize the question with the same model."""
    return model.encode(question, normalize_embeddings=True).tolist()
