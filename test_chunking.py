import statistics
import sys
from collections import Counter

from ingest.chunk import build_and_save_chunks

pdf = sys.argv[1] if len(sys.argv) > 1 else "data/pdfs/notes03.pdf"
chunks = build_and_save_chunks(pdf)

by_type = Counter(c["chunk_type"] for c in chunks)
ref_count = sum(1 for c in chunks if c["is_references"])
toks = [c["token_count"] for c in chunks]
over_limit = [c for c in chunks if c["token_count"] > 480]

print(f"PDF: {pdf} | total chunks: {len(chunks)}")
print(f"by_type: {dict(by_type)} | is_references: {ref_count}")
print(
    f"tokens -> min={min(toks)}, median={int(statistics.median(toks))}, "
    f"max={max(toks)} | >480 tokens: {len(over_limit)}"
)
if over_limit:
    print("Oversized chunks (check if large table/figure):")
    for c in over_limit:
        print(f"  p{c['page_no']} | {c['chunk_type']} | {c['token_count']} tok | {c['section_title'][:50]}")

print("\n--- Sample chunks (first of each type) ---")
shown = set()
for c in chunks:
    key = (c["chunk_type"], c["is_references"])
    if key in shown:
        continue
    shown.add(key)
    print(f"\n[{c['chunk_type'].upper()} | ref={c['is_references']} | p{c['page_no']}-{c['page_end']} | {c['token_count']} tok]")
    print(f"section: {c['section_title']}")
    print(f"id:      {c['chunk_id']}")
    print(c["text"][:320].replace("\n", " "))