# test_hybrid.py
import time

from query.hybrid import retrieve_hybrid

TEST_CASES = [
    (
        "What bar deceleration rate eta produces significant asymmetric chevrons in model B1?",
        None,  # global across all 5 PDFs
    ),
    (
        "What is MAXSIZE in the array stack declaration?",
        None,  # global across all 5 PDFs
    ),
    (
        "What is the calculated refractive index of the glass slab and the unknown laser wavelength?",
        "messy01.pdf",  # file-scoped
    ),
    (
        "What is the stimulated emission cross-section of He-Ne 632.8 nm laser?",
        None,  # global across all 5 PDFs
    ),
]


def fmt_rank(rank: int | None, score: float | None) -> str:
    if rank is None:
        return "   -         "
    return f"#{rank:<2} ({score:>6.3f})"


for query, fname in TEST_CASES:
    scope = fname or "ALL 5 PDFs"
    t0 = time.perf_counter()
    hits = retrieve_hybrid(query, top_k=8, fetch_k=20, filename=fname)
    dt_ms = (time.perf_counter() - t0) * 1000

    print("=" * 105)
    print(f"QUERY [{scope}] ({dt_ms:.1f} ms): {query}")
    print(f"{'RRF#':<5} {'RRF':<8} {'Dense (cos)':<14} {'Sparse (BM25)':<14} {'File':<15} {'Pg':<4} {'Type':<6} Section")
    print("-" * 105)
    for h in hits:
        print(
            f"#{h['rrf_rank']:<4} {h['rrf_score']:<8.5f} "
            f"{fmt_rank(h['dense_rank'], h['dense_score']):<14} "
            f"{fmt_rank(h['sparse_rank'], h['sparse_score']):<14} "
            f"{h['filename']:<15} p{h['page_no']:<3} {h['chunk_type']:<6} "
            f"{h['section_title'][:32]}"
        )