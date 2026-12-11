# test_rag.py
import time

from core.llm import DEFAULT_MODEL, get_provider
from query.answer import answer_query

TEST_CASES = [
    (
        "What bar deceleration rate eta produces significant asymmetric chevrons in model B1?",
        None,
    ),
    (
        "What is MAXSIZE in the array stack declaration, and where is stack overflow checked?",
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
        None,  # unanswerable control -> expect abstained=True
    ),
]

print(f"Running Scholia RAG test | provider={get_provider()} | model={DEFAULT_MODEL}")

passed_structured = 0
for idx, (query, fname) in enumerate(TEST_CASES, start=1):
    scope = fname or "ALL 5 PDFs"
    res = answer_query(query, filename=fname, model=DEFAULT_MODEL)
    lat = res["latency_ms"]
    if not res["parse_fallback"]:
        passed_structured += 1

    print("=" * 105)
    print(f"[{idx}/{len(TEST_CASES)}] Q [{scope}]: {query}")
    print(
        f"Structured: abstained={res['abstained']} | confidence={res['confidence']} "
        f"| fallback={res['parse_fallback']} | top_rerank={res['top_rerank_score']}"
    )
    print(
        f"Latency: hybrid={lat['hybrid']}ms | rerank={lat['rerank']}ms | llm={lat['llm']}ms "
        f"| total={lat['total']}ms | tokens={res['usage']['input_tokens']}in/{res['usage']['output_tokens']}out"
    )
    print("\nANSWER:")
    print(res["answer"])
    if res["abstention_reason"]:
        print(f"ABSTENTION REASON: {res['abstention_reason']}")

    print(f"\nVERIFIED CITATIONS ({len(res['citations'])} of {len(res['sources'])} context blocks):")
    for c in res["citations"]:
        print(f"  [{c['ref_idx']}] {c['filename']} p.{c['page_label']} ({c['chunk_type']}) -> {c['evidence_note']}")

    # Gentle spacing to stay comfortably under NVIDIA NIM's ~40 RPM limit
    if idx < len(TEST_CASES):
        time.sleep(1.5)

print("=" * 105)
print(f"Structured output parsed cleanly: {passed_structured}/{len(TEST_CASES)}")