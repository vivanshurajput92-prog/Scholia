import sys
import time
from pathlib import Path

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from ingest.index import index_document, search_dense, search_sparse, total_points

args = [a for a in sys.argv[1:] if not a.startswith("--")]
force = "--force" in sys.argv[1:]
run_all = "--all" in sys.argv[1:]

pdfs = (
    sorted(Path("data/pdfs").glob("*.pdf"))
    if run_all
    else [Path(args[0] if args else "data/pdfs/notes02.pdf")]
)

for pdf in pdfs:
    t0 = time.perf_counter()
    n, skipped = index_document(pdf, force=force)
    dt = time.perf_counter() - t0
    print(f"{pdf.name:<15} | points={n:>3} | skipped={str(skipped):<5} | {dt:.2f}s | collection_total={total_points()}")

# Idempotency check on the last processed PDF
last_pdf = pdfs[-1]
n2, skipped2 = index_document(last_pdf, force=False)
print(f"\nIdempotency check ({last_pdf.name}): points={n2}, skipped={skipped2} (expect True), total={total_points()}")

# Dense vs BM25 sanity check scoped to the last processed PDF
sample_queries = {
    "research01.pdf": "What bar deceleration rate eta produces significant asymmetric chevrons in model B1?",
    "messy01.pdf": "What is the roll number and refractive index of the glass slab?",
    "notes01.pdf": "What happens to upper level population when saturation intensity is reached?",
    "notes02.pdf": "What is the stimulated emission cross-section of He-Ne 632.8 nm laser?",
    "notes03.pdf": "What is MAXSIZE in the array stack declaration?",
}
q = sample_queries.get(last_pdf.name, "summary of main results")
print(f"\nQuery ({last_pdf.name}): {q}")

print("\n--- Top 5 DENSE (BGE-base) ---")
for hit in search_dense(q, top_k=5, filename=last_pdf.name):
    p = hit.payload
    preview = p["text"][:90].replace("\n", " ")
    print(f"  score={hit.score:.4f} | p{p['page_no']:>2} | {p['chunk_type']:<6} | {p['section_title'][:35]:<35} | {preview}")

print("\n--- Top 5 SPARSE (BM25) ---")
for hit in search_sparse(q, top_k=5, filename=last_pdf.name):
    p = hit.payload
    preview = p["text"][:90].replace("\n", " ")
    print(f"  score={hit.score:.4f} | p{p['page_no']:>2} | {p['chunk_type']:<6} | {p['section_title'][:35]:<35} | {preview}")