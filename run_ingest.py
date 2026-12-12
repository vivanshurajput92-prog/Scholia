# run_ingest.py
"""
Scholia — Unified Dual-Branch Ingestion Entry Point.

Pipeline per PDF:
  1. PyMuPDF page rendering + Docling layout/table/figure parsing -> doc.json
  2. VLM figure crop summarization -> vision.json
  3. Parent-child chunking + BGE dense & BM25 sparse indexing -> Qdrant `text_chunks`
  4. ColModernVBERT page multivector indexing (MaxSim) -> Qdrant `pages_visual`

Usage:
  py run_ingest.py                         # ingest all PDFs in data/pdfs/
  py run_ingest.py --pdf data/pdfs/a.pdf   # ingest one PDF
  py run_ingest.py --force                 # force full re-parse & re-index
  py run_ingest.py --skip-vision           # skip VLM figure summaries
"""

import argparse
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env", override=True)
warnings.filterwarnings(
    "ignore", message="The model 'Qdrant/colmodernvbert' has been updated"
)

from ingest.cache import doc_dir, doc_id_for
from ingest.index import TEXT_COLLECTION, get_client, index_document
from ingest.parse import ingest_pdf
from ingest.vision import VISION_MODEL, enrich_document_figures
from ingest.visual_index import (
    VISUAL_COLLECTION,
    ensure_visual_collection,
    index_visual_document,
)


def ingest_one(
    pdf_path: Path,
    *,
    force: bool = False,
    skip_vision: bool = False,
    vision_model: str = VISION_MODEL,
    vision_sleep: float = 1.6,
    visual_batch_size: int = 2,
) -> dict:
    t0 = time.perf_counter()
    doc_id = doc_id_for(pdf_path)
    base_dir = doc_dir(doc_id)

    print(f"\n{'=' * 64}")
    print(f"PDF: {pdf_path.name}  (doc_id={doc_id})")
    print(f"{'=' * 64}")

    # Stage 1: PyMuPDF page rendering + Docling parsing
    t1 = time.perf_counter()
    doc_data, parse_cached = ingest_pdf(pdf_path, force=force)
    n_pages = doc_data["num_pages"]
    n_elems = len(doc_data.get("elements", []))
    print(
        f"[1/4] Parse + Render : {n_pages} pages, {n_elems} elements "
        f"({'CACHED' if parse_cached else 'PARSED'}, {time.perf_counter() - t1:.1f}s)"
    )

    # Stage 2: VLM figure crop summarization
    t2 = time.perf_counter()
    if skip_vision:
        print("[2/4] Vision Summary : SKIPPED (--skip-vision)")
    else:
        enrich_document_figures(
            pdf_path,
            model=vision_model,
            sleep_sec=vision_sleep,
            force=force,
        )
        print(f"[2/4] Vision Summary : done ({time.perf_counter() - t2:.1f}s)")

    # If vision.json was updated more recently than chunks.json, rebuild & re-upsert text chunks
    vision_path = base_dir / "vision.json"
    chunks_path = base_dir / "chunks.json"
    vision_newer = (
        vision_path.exists()
        and (not chunks_path.exists() or vision_path.stat().st_mtime > chunks_path.stat().st_mtime)
    )

    # Stage 3: Chunking + Dense (BGE) & Sparse (BM25) Qdrant indexing
    t3 = time.perf_counter()
    n_text, text_skipped = index_document(pdf_path, force=(force or vision_newer))
    print(
        f"[3/4] Text Index     : {n_text} chunks in `{TEXT_COLLECTION}` "
        f"({'CACHED' if text_skipped else 'INDEXED'}, {time.perf_counter() - t3:.1f}s)"
    )

    # Stage 4: ColModernVBERT MaxSim visual page indexing
    t4 = time.perf_counter()
    n_vis, vis_skipped = index_visual_document(
        pdf_path, force=force, batch_size=visual_batch_size
    )
    print(
        f"[4/4] Visual Index   : {n_vis} pages in `{VISUAL_COLLECTION}` "
        f"({'CACHED' if vis_skipped else 'INDEXED'}, {time.perf_counter() - t4:.1f}s)"
    )

    elapsed = time.perf_counter() - t0
    print(f"Done {pdf_path.name} in {elapsed:.1f}s.")
    return {
        "filename": pdf_path.name,
        "doc_id": doc_id,
        "pages": n_pages,
        "text_chunks": n_text,
        "visual_pages": n_vis,
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scholia Unified Dual-Branch Ingestion Pipeline"
    )
    parser.add_argument("--pdf", type=str, default=None, help="Single PDF path to ingest.")
    parser.add_argument("--pdf-dir", type=str, default="data/pdfs", help="Directory of PDFs.")
    parser.add_argument("--force", action="store_true", help="Force re-parse, re-summarize, and re-index.")
    parser.add_argument("--skip-vision", action="store_true", help="Skip VLM figure summarization.")
    parser.add_argument("--vision-model", type=str, default=VISION_MODEL, help="VLM model for figure summaries.")
    parser.add_argument("--sleep", type=float, default=1.6, help="Seconds to sleep between VLM figure calls.")
    parser.add_argument("--visual-batch-size", type=int, default=2, help="ColModernVBERT ONNX batch size.")
    args = parser.parse_args()

    pdfs = [Path(args.pdf)] if args.pdf else sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {args.pdf or args.pdf_dir}.")

    print(f"Scholia Ingestion | {len(pdfs)} PDF(s): {[p.name for p in pdfs]}")
    t_all = time.perf_counter()
    results = [
        ingest_one(
            pdf,
            force=args.force,
            skip_vision=args.skip_vision,
            vision_model=args.vision_model,
            vision_sleep=args.sleep,
            visual_batch_size=args.visual_batch_size,
        )
        for pdf in pdfs
    ]

    ensure_visual_collection()
    client = get_client()
    total_text = client.count(collection_name=TEXT_COLLECTION, exact=True).count
    total_vis = client.count(collection_name=VISUAL_COLLECTION, exact=True).count

    print(f"\n{'=' * 64}")
    print(f"INGESTION COMPLETE ({len(results)} PDF(s) in {time.perf_counter() - t_all:.1f}s)")
    print(f"  Qdrant `{TEXT_COLLECTION}`  : {total_text} points")
    print(f"  Qdrant `{VISUAL_COLLECTION}` : {total_vis} points")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()