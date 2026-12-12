#ingest/embed.py
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import SparseTextEmbedding
from qdrant_client import models
from sentence_transformers import SentenceTransformer

DENSE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
DENSE_DIM = 768
SPARSE_MODEL_NAME = "Qdrant/bm25"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_dense_model: SentenceTransformer | None = None
_sparse_model: SparseTextEmbedding | None = None


def get_dense_model() -> SentenceTransformer:
    global _dense_model
    if _dense_model is None:
        try:
            _dense_model = SentenceTransformer(DENSE_MODEL_NAME, local_files_only=True)
        except OSError:
            _dense_model = SentenceTransformer(DENSE_MODEL_NAME)
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        _sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    return _sparse_model


def embed_passages_dense(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed document chunks (no BGE query prefix)."""
    if not texts:
        return []
    vecs = get_dense_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.tolist()


def embed_query_dense(query: str) -> list[float]:
    """Embed a user query with BGE's official retrieval instruction prefix."""
    vec = get_dense_model().encode(
        BGE_QUERY_PREFIX + query.strip(),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vec.tolist()


def embed_passages_sparse(texts: list[str]) -> list[models.SparseVector]:
    """Compute BM25 sparse vectors for document chunks."""
    if not texts:
        return []
    return [
        models.SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )
        for emb in get_sparse_model().embed(texts)
    ]


def embed_query_sparse(query: str) -> models.SparseVector:
    """Compute BM25 sparse vector for a user query."""
    emb = next(get_sparse_model().query_embed([query.strip()]))
    return models.SparseVector(
        indices=emb.indices.tolist(),
        values=emb.values.tolist(),
    )