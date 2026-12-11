# test_rerank.py
import time

from query.hybrid import retrieve_hybrid
from query.rerank import rerank_candidates

TEST_CASES = [
    (
        "What bar deceleration rate eta produces significant asymmetric chevrons in model B1?",
        None,
    ),
    (
        "What is MAXSIZE in the array stack declaration?",
        None,
    ),
    (
        "What is the calculated refractive index of the glass slab and the unknown laser wavelength?",
        "messy01.pdf",
    ),
    (
        "What is the stimulated emission cross-section of He-Ne 632.8 nm laser?",
        None,
    ),
    (
        "What is the time complexity of Red-Black Tree deletion?",
        None,  # unanswerable control
    ),
]

for query, fname in TEST_CASES:
    scope = fname or "ALL 5 PDFs"

    t0 = time.perf_counter()
    pool = retrieve_hybrid(query, top_k=20, fetch_k=20, filename=fname)
    t_hybrid = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    top5 = rerank_candidates(query, pool, top_k=5)
    t_rerank = (time.perf_counter() - t1) * 1000

    print("=" * 110)
    print(f"QUERY [{scope}] | hybrid={t_hybrid:.0f}ms | rerank(20->5)={t_rerank:.0f}ms")
    print(f"  {query}")
    print(f"{'New#':<5} {'Old#':<6} {'Score':<8} {'Logit':<8} {'File':<15} {'Pg':<4} {'Type':<6} Section")
    print("-" * 110)
    for h in top5:
        print(
            f"#{h['rerank_rank']:<4} RRF#{h['rrf_rank']:<2} "
            f"{h['rerank_score']:<8.4f} {h['rerank_logit']:<+8.2f} "
            f"{h['filename']:<15} p{h['page_no']:<3} {h['chunk_type']:<6} "
            f"{h['section_title'][:36]}"
        )