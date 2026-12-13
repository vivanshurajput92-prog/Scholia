# ingest/visual_index.py
import argparse
import base64
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Iterator

import requests
from dotenv import load_dotenv
from qdrant_client import models
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ingest.cache import doc_dir, doc_id_for, resolve
from ingest.index import get_client
from ingest.parse import ingest_pdf, load_doc_json

load_dotenv()

VISUAL_EMBED_URL = os.getenv("VISUAL_EMBED_URL", "").strip().rstrip("/")
VISUAL_COLLECTION = os.getenv("VISUAL_COLLECTION", "").strip() or (
    "pages_visual_colqwen" if VISUAL_EMBED_URL else "pages_visual"
)
VISUAL_VECTOR_NAME = "colqwen" if VISUAL_EMBED_URL else "colmodernvbert"
VISUAL_MODEL_NAME = (
    f"remote:{VISUAL_EMBED_URL}"
    if VISUAL_EMBED_URL
    else os.getenv("VISUAL_EMBED_MODEL", "Qdrant/colmodernvbert")
)
VISUAL_DIM = 128
VISUAL_UPSERT_BATCH = 8
REMOTE_QUERY_TIMEOUT = 60
REMOTE_PAGES_TIMEOUT = 180

_visual_model = None
_http_session: requests.Session | None = None


def _get_http_session() -> requests.Session:
    """Persistent IPv4-only HTTP session for remote Kaggle/Modal endpoints."""
    global _http_session
    if _http_session is None:
        import urllib3.util.connection as urllib3_cn

        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

        session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=[502, 503, 504],
            allowed_methods=["POST", "GET"],
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _http_session = session
    return _http_session


def get_visual_model():
    """Lazy-loaded singleton ColModernVBERT ONNX model via FastEmbed (local fallback)."""
    global _visual_model
    if _visual_model is None:
        from fastembed import LateInteractionMultimodalEmbedding

        cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
        kwargs = {"model_name": os.getenv("VISUAL_EMBED_MODEL", "Qdrant/colmodernvbert")}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        _visual_model = LateInteractionMultimodalEmbedding(**kwargs)
    return _visual_model


def make_page_point_id(doc_id: str, page_no: int) -> str:
    """Deterministic UUIDv5 point ID per (doc_id, page_no)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"scholia:visual:{doc_id}:p{page_no}"))


def ensure_visual_collection() -> None:
    """Create the Qdrant MaxSim multivector collection if missing."""
    client = get_client()
    if client.collection_exists(VISUAL_COLLECTION):
        return

    client.create_collection(
        collection_name=VISUAL_COLLECTION,
        vectors_config={
            VISUAL_VECTOR_NAME: models.VectorParams(
                size=VISUAL_DIM,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            )
        },
    )

    if os.getenv("QDRANT_URL"):
        for field, schema in [
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
            ("page_no", models.PayloadSchemaType.INTEGER),
        ]:
            client.create_payload_index(
                collection_name=VISUAL_COLLECTION,
                field_name=field,
                field_schema=schema,
            )


def count_visual_doc_points(doc_id: str) -> int:
    ensure_visual_collection()
    return get_client().count(
        collection_name=VISUAL_COLLECTION,
        count_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ),
        exact=True,
    ).count


def delete_visual_doc_points(doc_id: str) -> None:
    ensure_visual_collection()
    get_client().delete(
        collection_name=VISUAL_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        ),
    )


def embed_visual_query(query: str) -> list[list[float]]:
    """Encode a text query into (num_tokens, 128) multivectors."""
    if VISUAL_EMBED_URL:
        resp = _get_http_session().post(
            f"{VISUAL_EMBED_URL}/embed-query",
            json={"queries": [query]},
            timeout=REMOTE_QUERY_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["vectors"][0]

    vec = next(get_visual_model().embed_text(query))
    return vec.astype("float32").tolist()


def _iter_page_embeddings(
    img_paths: list[str],
    batch_size: int = 2,
) -> Iterator[list[list[float]]]:
    """Yield (num_tokens, 128) page embeddings via remote GPU or local FastEmbed."""
    if VISUAL_EMBED_URL:
        session = _get_http_session()
        remote_batch = max(batch_size, 4)
        for i in range(0, len(img_paths), remote_batch):
            chunk_paths = img_paths[i : i + remote_batch]
            images_b64 = [
                base64.b64encode(Path(p).read_bytes()).decode("ascii")
                for p in chunk_paths
            ]
            resp = session.post(
                f"{VISUAL_EMBED_URL}/embed-pages",
                json={"images_b64": images_b64},
                timeout=REMOTE_PAGES_TIMEOUT,
            )
            resp.raise_for_status()
            for vec in resp.json()["vectors"]:
                yield vec
        return

    model = get_visual_model()
    for emb in model.embed_image(img_paths, batch_size=batch_size):
        yield emb.astype("float32").tolist()


def index_visual_document(
    pdf_path: str | Path,
    force: bool = False,
    batch_size: int = 2,
) -> tuple[int, bool]:
    """
    Embed all rasterized page PNGs of one PDF and upsert into Qdrant.
    Returns (num_pages_indexed, skipped_existing).
    """
    ensure_visual_collection()
    pdf_path = Path(pdf_path)
    doc_id = doc_id_for(pdf_path)
    doc_json = doc_dir(doc_id) / "doc.json"
    doc_data = load_doc_json(doc_id) if doc_json.exists() else ingest_pdf(pdf_path)[0]
    filename = doc_data["filename"]
    pages = doc_data.get("pages", [])

    existing = count_visual_doc_points(doc_id)
    if existing == len(pages) and existing > 0 and not force:
        return existing, True

    if existing > 0:
        delete_visual_doc_points(doc_id)

    valid_pages: list[dict] = []
    img_paths: list[str] = []
    for p in pages:
        abs_path = resolve(p["image_path"])
        if abs_path.exists():
            valid_pages.append(p)
            img_paths.append(str(abs_path))

    if not valid_pages:
        return 0, False

    client = get_client()
    t0 = time.perf_counter()
    pending_points: list[models.PointStruct] = []

    for idx, (page_meta, emb_vec) in enumerate(
        zip(valid_pages, _iter_page_embeddings(img_paths, batch_size=batch_size)),
        start=1,
    ):
        pno = int(page_meta["page_no"])
        pending_points.append(
            models.PointStruct(
                id=make_page_point_id(doc_id, pno),
                vector={VISUAL_VECTOR_NAME: emb_vec},
                payload={
                    "doc_id": doc_id,
                    "filename": filename,
                    "page_no": pno,
                    "image_path": page_meta["image_path"],
                    "width": page_meta.get("width"),
                    "height": page_meta.get("height"),
                },
            )
        )
        if len(pending_points) >= VISUAL_UPSERT_BATCH:
            client.upsert(
                collection_name=VISUAL_COLLECTION,
                points=pending_points,
                wait=True,
            )
            pending_points = []
        if idx % 5 == 0 or idx == len(valid_pages):
            elapsed = time.perf_counter() - t0
            print(f"  [{filename}] embedded {idx}/{len(valid_pages)} pages ({elapsed:.1f}s)")

    if pending_points:
        client.upsert(
            collection_name=VISUAL_COLLECTION,
            points=pending_points,
            wait=True,
        )

    return len(valid_pages), False


def search_visual_pages(
    query: str,
    top_k: int = 5,
    filename: str | None = None,
    doc_id: str | None = None,
) -> list[dict]:
    """Search Qdrant visual collection using MaxSim."""
    ensure_visual_collection()
    must: list[models.Condition] = []
    if filename:
        must.append(models.FieldCondition(key="filename", match=models.MatchValue(value=filename)))
    if doc_id:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
    q_filter = models.Filter(must=must) if must else None

    hits = get_client().query_points(
        collection_name=VISUAL_COLLECTION,
        query=embed_visual_query(query),
        using=VISUAL_VECTOR_NAME,
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    ).points

    results: list[dict] = []
    for rank, pt in enumerate(hits, start=1):
        pl = pt.payload or {}
        results.append({
            "point_id": str(pt.id),
            "doc_id": pl.get("doc_id"),
            "filename": pl.get("filename"),
            "page_no": pl.get("page_no"),
            "image_path": pl.get("image_path"),
            "visual_rank": rank,
            "visual_score": round(float(pt.score), 4),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Scholia Visual Page Indexer (Remote GPU / Local FastEmbed)")
    parser.add_argument("--pdf", type=str, default=None, help="Single PDF path to index.")
    parser.add_argument("--pdf-dir", type=str, default="data/pdfs", help="Directory of PDFs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Images per batch (default: 4).")
    parser.add_argument("--force", action="store_true", help="Re-embed pages even if already indexed.")
    args = parser.parse_args()

    pdfs = [Path(args.pdf)] if args.pdf else sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {args.pdf or args.pdf_dir}.")

    mode = "REMOTE" if VISUAL_EMBED_URL else "LOCAL"
    print(f"Mode: {mode} | Collection: {VISUAL_COLLECTION} ({VISUAL_VECTOR_NAME}) | Model: {VISUAL_MODEL_NAME}")
    print(f"PDFs: {[p.name for p in pdfs]}")
    for pdf in pdfs:
        n, skipped = index_visual_document(pdf, force=args.force, batch_size=args.batch_size)
        tag = "CACHED" if skipped else "INDEXED"
        print(f"  -> {pdf.name}: {n} pages ({tag})")


if __name__ == "__main__":
    main()