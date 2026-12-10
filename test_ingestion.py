# test_ingestion.py
import sys
from collections import Counter

from ingest.cache import doc_dir, resolve
from ingest.parse import ingest_pdf

args = [a for a in sys.argv[1:] if a != "--force"]
force = "--force" in sys.argv[1:]
pdf = args[0] if args else "data/pdfs/research01.pdf"

doc_data, from_cache = ingest_pdf(pdf, force=force)
doc_json_path = doc_dir(doc_data["doc_id"]) / "doc.json"

print(f"file:   {doc_data['filename']} (doc_id={doc_data['doc_id']})")
print(
    f"cached: {from_cache} | doc.json={doc_json_path.exists()} | "
    f"page1={resolve(doc_data['pages'][0]['image_path']).exists()}"
)
print(f"pages:  {doc_data['num_pages']} | elements: {len(doc_data['elements'])}")
print("counts:", dict(Counter(e["type"] for e in doc_data["elements"])))

# Confirm immediate cache hit on reload
_, cached_again = ingest_pdf(pdf, force=False)
print(f"reload: cached={cached_again} (expect True)\n")

for e in doc_data["elements"]:
    preview = (
        e.get("text")
        or e.get("caption")
        or e.get("ocr_text")
        or e.get("markdown")
        or ""
    )[:70].replace("\n", " ")
    print(f'p{e["page_no"]:>2} | {e["type"]:<14} | {preview}')