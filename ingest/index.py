#ingest/index.py
import atexit
import os
from pathlib import Path

from qdrant_client import QdrantClient, models

from ingest.cache import doc_dir, doc_id_for, resolve
from ingest.chunk import build_and_save_chunks, load_chunks_json
from ingest.embed import (
    DENSE_DIM,
    embed_passages_dense,
    embed_passages_sparse,
    embed_query_dense,
    embed_query_sparse,
)

TEXT_COLLECTION = "text_chunks"
UPSERT_BATCH_SIZE = 64

_client: QdrantClient | None = None


def _close_client() -> None:
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
        _client = None


atexit.register(_close_client)


def get_client() -> QdrantClient:
    """Singleton Qdrant client (local disk by default, cloud if QDRANT_URL is set)."""
    global _client
    if _client is None:
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if url:
            _client = QdrantClient(url=url, api_key=api_key)
        else:
            qdrant_path = resolve("qdrant")
            qdrant_path.mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=str(qdrant_path))
    return _client


def ensure_text_collection() -> None:
    """Create the hybrid dense + BM25 sparse `text_chunks` collection if missing."""
    client = get_client()
    if client.collection_exists(TEXT_COLLECTION):
        return

    client.create_collection(
        collection_name=TEXT_COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )

    if os.getenv("QDRANT_URL"):
        for field, schema in [
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
            ("chunk_type", models.PayloadSchemaType.KEYWORD),
            ("is_references", models.PayloadSchemaType.BOOL),
        ]:
            client.create_payload_index(
                collection_name=TEXT_COLLECTION,
                field_name=field,
                field_schema=schema,
            )


def count_doc_points(doc_id: str) -> int:
    ensure_text_collection()
    return get_client().count(
        collection_name=TEXT_COLLECTION,
        count_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ),
        exact=True,
    ).count


def total_points() -> int:
    ensure_text_collection()
    return get_client().count(collection_name=TEXT_COLLECTION, exact=True).count


def delete_doc_points(doc_id: str) -> None:
    ensure_text_collection()
    get_client().delete(
        collection_name=TEXT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        ),
    )


def index_document(pdf_path: str | Path, force: bool = False) -> tuple[int, bool]:
    """
    Chunk (if needed) and upsert one PDF into Qdrant `text_chunks`.
    Returns (num_points_for_doc, skipped_existing).
    """
    ensure_text_collection()
    doc_id = doc_id_for(pdf_path)

    existing = count_doc_points(doc_id)
    if existing > 0 and not force:
        return existing, True

    chunks_path = doc_dir(doc_id) / "chunks.json"
    if chunks_path.exists() and not force:
        chunks = load_chunks_json(doc_id)
    else:
        chunks = build_and_save_chunks(pdf_path)

    if not chunks:
        return 0, False

    if existing > 0:
        delete_doc_points(doc_id)

    embed_texts = [c["embed_text"] for c in chunks]
    dense_vecs = embed_passages_dense(embed_texts)
    sparse_vecs = embed_passages_sparse(embed_texts)

    points: list[models.PointStruct] = []
    for chunk, dvec, svec in zip(chunks, dense_vecs, sparse_vecs):
        payload = {k: v for k, v in chunk.items() if k != "embed_text"}
        points.append(
            models.PointStruct(
                id=chunk["chunk_id"],
                vector={"dense": dvec, "sparse": svec},
                payload=payload,
            )
        )

    client = get_client()
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=TEXT_COLLECTION,
            points=points[start : start + UPSERT_BATCH_SIZE],
            wait=True,
        )

    return len(points), False


def build_filter(
    filename: str | None = None,
    doc_id: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
) -> models.Filter | None:
    must: list[models.Condition] = []
    must_not: list[models.Condition] = []

    if filename:
        must.append(models.FieldCondition(key="filename", match=models.MatchValue(value=filename)))
    if doc_id:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
    if chunk_types:
        must.append(models.FieldCondition(key="chunk_type", match=models.MatchAny(any=chunk_types)))
    if not include_references:
        must_not.append(models.FieldCondition(key="is_references", match=models.MatchValue(value=True)))

    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def search_dense(
    query: str,
    top_k: int = 5,
    filename: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
) -> list[models.ScoredPoint]:
    ensure_text_collection()
    q_filter = build_filter(
        filename=filename,
        chunk_types=chunk_types,
        include_references=include_references,
    )
    return get_client().query_points(
        collection_name=TEXT_COLLECTION,
        query=embed_query_dense(query),
        using="dense",
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    ).points


def search_sparse(
    query: str,
    top_k: int = 5,
    filename: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
) -> list[models.ScoredPoint]:
    ensure_text_collection()
    q_filter = build_filter(
        filename=filename,
        chunk_types=chunk_types,
        include_references=include_references,
    )
    return get_client().query_points(
        collection_name=TEXT_COLLECTION,
        query=embed_query_sparse(query),
        using="sparse",
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    ).points