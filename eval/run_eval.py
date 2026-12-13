# eval/run_eval.py
import argparse
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from core.llm import DEFAULT_MODEL, get_llm, get_provider
from ingest.cache import resolve
from ingest.index import TEXT_COLLECTION, ensure_text_collection, get_client
from ingest.visual_index import search_visual_pages
from query.answer import answer_query
from query.hybrid import retrieve_hybrid
from query.multimodal import VLM_MODEL, _encode_jpeg_data_url, fuse_pages_rrf
from query.rerank import rerank_candidates

DEFAULT_JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
RESULTS_DIR = Path("eval/results")


# ---------------------------------------------------------------------------
# 1. LLM-as-a-Judge Schema & Prompts
# ---------------------------------------------------------------------------
class JudgeVerdict(BaseModel):
    correctness: int = Field(
        ge=0,
        le=2,
        description=(
            "2 = accurate and covers all key facts/numbers in reference_answer; "
            "1 = partially correct or misses a secondary part; "
            "0 = incorrect, hallucinated, or wrongly abstained on an answerable question."
        ),
    )
    faithfulness: int = Field(
        ge=0,
        le=2,
        description=(
            "2 = every claim in generated_answer is strictly supported by retrieved_context or attached page images; "
            "1 = minor unsupported extrapolation; "
            "0 = relies on outside knowledge or contradicts retrieved_context/page images."
        ),
    )
    rationale: str = Field(
        description="1-2 concise sentences explaining the correctness and faithfulness scores."
    )


JUDGE_SYSTEM = (
    "You are a strict, impartial academic benchmark evaluator for a multimodal RAG system.\n"
    "Return ONLY a JSON object with integer fields `correctness` (0-2), `faithfulness` (0-2), and string `rationale`.\n"
    "Rules:\n"
    "1. Score `correctness` against `REFERENCE ANSWER` (accept equivalent notation, minor rounding, and concise phrasing if all key facts/numbers are present).\n"
    "2. Score `faithfulness` strictly against `RETRIEVED CONTEXT` AND any `ATTACHED PAGE IMAGES` (do NOT penalize facts clearly visible in the attached page images).\n"
    "3. If `IS_UNANSWERABLE` is true: score correctness=2 and faithfulness=2 ONLY if `ABSTAINED` is true and no outside answer was leaked; otherwise score 0 for both."
)

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", JUDGE_SYSTEM),
    (
        "human",
        "QUESTION: {question}\n"
        "IS_UNANSWERABLE: {is_unanswerable}\n"
        "REFERENCE ANSWER: {reference_answer}\n\n"
        "RETRIEVED CONTEXT:\n{retrieved_context}\n\n"
        "GENERATED ANSWER (abstained={abstained}):\n{generated_answer}",
    ),
])


# ---------------------------------------------------------------------------
# 2. Corpus Filename Resolution & Ground-Truth Doc Mapping
# ---------------------------------------------------------------------------
DOC_ALIASES = {
    "messy01": "handwritten01.pdf",
    "notes02_2": "notes02.pdf",
}


def _get_indexed_filenames() -> set[str]:
    ensure_text_collection()
    client = get_client()
    filenames: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=TEXT_COLLECTION,
            limit=500,
            offset=offset,
            with_payload=["filename"],
            with_vectors=False,
        )
        for p in points:
            if p.payload and p.payload.get("filename"):
                filenames.add(p.payload["filename"])
        if offset is None:
            break
    return filenames


def _build_page_image_map() -> dict[tuple[str, int], str]:
    """Map (filename, page_no) -> relative image_path from cached doc.json files."""
    mapping: dict[tuple[str, int], str] = {}
    cache_root = Path("data/cache")
    if not cache_root.exists():
        return mapping
    for doc_json in cache_root.rglob("doc.json"):
        try:
            data = json.loads(doc_json.read_text(encoding="utf-8"))
            fname = data.get("filename")
            for p in data.get("pages", []):
                if fname and p.get("page_no") is not None and p.get("image_path"):
                    mapping[(str(fname), int(p["page_no"]))] = p["image_path"]
        except Exception:
            continue
    return mapping


def _resolve_doc_name(doc: str | None, indexed_files: set[str]) -> str | None:
    if not doc:
        return None
    if doc in indexed_files:
        return doc
    stem = Path(doc).stem.lower()
    if stem in DOC_ALIASES and DOC_ALIASES[stem] in indexed_files:
        return DOC_ALIASES[stem]
    for f in sorted(indexed_files):
        f_stem = Path(f).stem.lower()
        if f_stem == stem or stem.startswith(f_stem) or f_stem.startswith(stem):
            return f
    return doc


def _infer_expected_doc(row: dict, indexed_files: set[str]) -> str | None:
    if row.get("type") == "unanswerable":
        return None
    if row.get("doc"):
        return _resolve_doc_name(row["doc"], indexed_files)

    q = (row.get("question", "") + " " + row.get("reference_answer", "")).lower()

    # 1. handwritten01.pdf (Michelson Interferometer)
    if any(
        k in q
        for k in (
            "michelson",
            "glass slab",
            "532 nm",
            "569.56",
            "1.64",
            "least count",
            "micrometer calibration",
            "unknown laser wavelength",
            "unknown wavelength table",
            "circular interference fringe",
        )
    ):
        return _resolve_doc_name("handwritten01.pdf", indexed_files)

    # 2. handwritten02.pdf (Tensor Algebra / EP2103)
    if any(
        k in q
        for k in (
            "tensor algebra",
            "ep2103",
            "kronecker delta",
            "levi-civita",
            "continuum mechanics",
            "elasticity tensor",
            "stress tensor",
            "rotation tensor",
            "strain fields",
            "manoranjan kar",
            "shrestha das",
            "permutation tensor",
            "alternating tensor",
            "laplacian differential operator",
        )
    ):
        return _resolve_doc_name("handwritten02.pdf", indexed_files)

    # 3. notes03.pdf (Stacks)
    if any(
        k in q
        for k in (
            "stack",
            "maxsize",
            "lifo",
            "infix",
            "postfix",
            "prefix",
            "opstack",
            "malloc",
            "isempty",
            "linked-list",
            "push operation",
            "pop operation",
            "pointer links",
            "reverse polish",
        )
    ):
        return _resolve_doc_name("notes03.pdf", indexed_files)

    # 4. research01.pdf (Milky Way Radial Chevrons)
    if any(
        k in q
        for k in (
            "zhu et al",
            "donlon",
            "causticality",
            "chevron",
            "gaia",
            "prograde",
            "retrograde",
            "fe/h",
            "isolated n-body",
            "bar models",
            "model b1",
            "gse-like",
            "vrm-like",
            "test-particle bar",
            "d2 model",
            "satellite disk",
            "mw disk",
            "mw dm halo",
            "flattened component",
        )
    ):
        return _resolve_doc_name("research01.pdf", indexed_files)

    # 5. notes05.pdf (Multibeam Interference / Fabry-Perot)
    if any(
        k in q
        for k in (
            "fabry-perot",
            "fabry",
            "finesse",
            "etalon",
            "multi-beam",
            "multiple-beam",
            "4999.98",
            "5000 angstrom",
            "example 16.1",
            "figure 16.4",
            "figure 16.5",
            "resolving power",
            "just resolved",
            "flatness tolerance",
            "dual-lens",
            "transmittivity",
        )
    ):
        return _resolve_doc_name("notes05.pdf", indexed_files)

    # 6. notes04.pdf (Lecture_Lasers_10: Laser Pumping & Semiconductor Lasers)
    if any(
        k in q
        for k in (
            "laser pumping",
            "optical pumping",
            "particle pumping",
            "indirect pumping",
            "direct pumping",
            "pump-and-transfer",
            "lecture_lasers_10",
            "gaas",
            "homojunction",
            "heterojunction",
            "quantum well",
            "minimum pumping flux",
            "reaction probability k_0u",
            "intermediate level q",
            "diffusion length",
            "recombination time",
        )
    ):
        return _resolve_doc_name("notes04.pdf", indexed_files)

    # 7. notes07.pdf (Quantum Mechanics 12-09-2026: Pictures & Wave Function Genesis)
    if any(
        k in q
        for k in (
            "schrodinger's picture",
            "heisenberg's picture",
            "nobel prize 1933",
            "genesis of wave function",
            "formulation of wave function",
            "standing-wave probability",
            "classical wave theory",
        )
    ):
        return _resolve_doc_name("notes07.pdf", indexed_files)

    # 8. notes06.pdf (Quantum Mechanics 19-09-2026: Continuity, Commutator, Uncertainty, Complementarity)
    if any(
        k in q
        for k in (
            "probability current density",
            "continuity equation",
            "canonical commutator",
            "[x, p_x]",
            "momentum-space fourier",
            "complementarity",
            "50 feet",
            "heisenberg uncertainty principle",
            "|phi(k)|^2",
            "postulate-3",
            "wave propagation on slides 14-15",
        )
    ):
        return _resolve_doc_name("notes06.pdf", indexed_files)

    # 9. notes02.pdf (Lecture_Lasers_6: Geometry, Cross-Section Table, Mirrors, Divergence)
    if any(
        k in q
        for k in (
            "he-ne",
            "632.8",
            "ti:al2o3",
            "nd:glass",
            "nd:yag",
            "argon",
            "co2",
            "excimer",
            "two-mirror",
            "one-mirror",
            "spherical gain",
            "sphere",
            "divergence",
            "l_sat/d_a",
            "800.0 nm",
            "cross-section table",
            "cross-sections for various lasers",
            "amplifier length versus intensity",
            "short-wavelength lasers",
        )
    ):
        return _resolve_doc_name("notes02.pdf", indexed_files)

    # 10. notes01.pdf (Lecture_Lasers-5: Saturation Intensity & Gain Length l_g)
    if any(
        k in q
        for k in (
            "saturation intensity",
            "saturation length",
            "gain length",
            "l_g",
            "pumping flux",
            "r_u",
            "end region",
            "radiative decay",
            "upper laser level lifetimes",
            "tau_u",
            "absorptive/gain material",
            "two-level energy diagram",
            "cylindrical gain medium",
        )
    ):
        return _resolve_doc_name("notes01.pdf", indexed_files)

    return None


def _chunk_pages(item: dict) -> set[int]:
    p_start = item.get("page_no")
    p_end = item.get("page_end") or p_start
    if p_start is None:
        return set()
    return set(range(int(p_start), int(p_end) + 1))


def _parse_page_label(label: object) -> set[int]:
    s = str(label or "").strip()
    if not s:
        return set()
    m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return set(range(min(a, b), max(a, b) + 1))
    return {int(tok) for tok in re.findall(r"\d+", s)}


def _extract_source_text(src: dict) -> str:
    for key in ("text", "parent_text", "content", "context_text", "chunk_text", "excerpt", "snippet", "preview"):
        val = src.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return src.get("section_title") or ""


def _validate_benchmark_mapping(questions: list[dict], indexed_files: set[str]) -> None:
    missing_docs: list[str] = []
    unresolved_exp: list[str] = []
    for q in questions:
        if q.get("scope") == "doc" and q.get("doc"):
            resolved = _resolve_doc_name(q["doc"], indexed_files)
            if resolved not in indexed_files:
                missing_docs.append(f"{q['id']}:{q['doc']}->{resolved}")
        if q["type"] == "unanswerable":
            continue
        exp = _infer_expected_doc(q, indexed_files)
        if not exp or exp not in indexed_files:
            unresolved_exp.append(f"{q['id']}->{exp}")

    if missing_docs:
        print(f"WARNING: Doc-scoped questions with unmatched filename in Qdrant: {missing_docs}")
    if unresolved_exp:
        print(f"WARNING: Answerable questions with unresolved expected_doc: {unresolved_exp}")


def _call_with_retry(fn, max_attempts: int = 3, base_delay: float = 3.0):
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait = base_delay * (2 ** (attempt - 1))
                print(f"    [retry {attempt}/{max_attempts - 1}] {type(exc).__name__}: waiting {wait:.1f}s...")
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# 3. Stage 1: Full Retrieval Ablation Ladder (0 LLM calls)
# ---------------------------------------------------------------------------
def _score_hits(
    q: dict,
    hits: list[dict],
    exp_doc: str | None,
    exp_pages: set[int],
    latency_ms: float,
) -> dict:
    doc_hit = 0
    page_hits: set[int] = set()
    first_rr = 0.0
    hit_at_1 = 0

    for rank_idx, h in enumerate(hits, start=1):
        h_doc = h.get("filename")
        doc_ok = (exp_doc is None) or (h_doc == exp_doc)
        if doc_ok:
            doc_hit = 1
            overlap = _chunk_pages(h) & exp_pages
            if overlap:
                page_hits |= overlap
                if first_rr == 0.0:
                    first_rr = 1.0 / rank_idx
                if rank_idx == 1:
                    hit_at_1 = 1

    page_recall = (len(page_hits) / len(exp_pages)) if exp_pages else 1.0
    any_page_hit = 1 if page_hits else 0

    return {
        "id": q["id"],
        "type": q["type"],
        "scope": q["scope"],
        "expected_doc": exp_doc,
        "expected_pages": sorted(exp_pages),
        "doc_hit@5": doc_hit,
        "hit@1": hit_at_1,
        "any_page_hit@5": any_page_hit,
        "page_recall@5": round(page_recall, 4),
        "mrr@5": round(first_rr, 4),
        "latency_ms": round(latency_ms, 1),
        "top_hits": [f"{h.get('filename')}:p{h.get('page_no')}" for h in hits[:5]],
    }


def _agg_retrieval(subset: list[dict]) -> dict:
    n = len(subset)
    if n == 0:
        return {
            "n": 0,
            "doc_hit@5": 0.0,
            "hit@1": 0.0,
            "any_page_hit@5": 0.0,
            "page_recall@5": 0.0,
            "mrr@5": 0.0,
            "avg_ms": 0.0,
        }
    return {
        "n": n,
        "doc_hit@5": round(sum(r["doc_hit@5"] for r in subset) / n, 4),
        "hit@1": round(sum(r["hit@1"] for r in subset) / n, 4),
        "any_page_hit@5": round(sum(r["any_page_hit@5"] for r in subset) / n, 4),
        "page_recall@5": round(sum(r["page_recall@5"] for r in subset) / n, 4),
        "mrr@5": round(sum(r["mrr@5"] for r in subset) / n, 4),
        "avg_ms": round(sum(r["latency_ms"] for r in subset) / n, 1),
    }


def run_retrieval_ablation(
    questions: list[dict],
    indexed_files: set[str],
    include_visual: bool = True,
    fetch_k: int = 20,
    rerank_pool: int = 12,
    top_k: int = 5,
) -> dict:
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    modes = [
        "dense",
        "sparse",
        "hybrid",
        "dense+rerank",
        "hybrid+rerank",
    ]
    if include_visual:
        modes += [
            "visual",
            "dense+visual",
            "hybrid+visual",
            "dual-branch",
        ]

    rows_by_mode: dict[str, list[dict]] = {m: [] for m in modes}
    per_question_traces: dict[str, dict] = {q["id"]: {} for q in answerable}

    t_start = time.perf_counter()
    total = len(answerable)

    for idx, q in enumerate(answerable, start=1):
        filter_doc = (
            _resolve_doc_name(q["doc"], indexed_files)
            if q.get("scope") == "doc" and q.get("doc")
            else None
        )
        exp_doc = _infer_expected_doc(q, indexed_files)
        exp_pages = {int(p) for p in q.get("expected_pages", [])}

        # 1. Dense (fetch rerank_pool once, slice top_k for dense-only)
        t0 = time.perf_counter()
        dense_pool = retrieve_hybrid(
            query=q["question"],
            top_k=rerank_pool,
            fetch_k=fetch_k,
            mode="dense",
            filename=filter_doc,
        )
        t_dense = (time.perf_counter() - t0) * 1000.0
        dense_top = dense_pool[:top_k]

        # 2. Sparse (BM25 only)
        t0 = time.perf_counter()
        sparse_top = retrieve_hybrid(
            query=q["question"],
            top_k=top_k,
            fetch_k=fetch_k,
            mode="sparse",
            filename=filter_doc,
        )[:top_k]
        t_sparse = (time.perf_counter() - t0) * 1000.0

        # 3. Hybrid (Dense + Sparse RRF, fetch rerank_pool once)
        t0 = time.perf_counter()
        hybrid_pool = retrieve_hybrid(
            query=q["question"],
            top_k=rerank_pool,
            fetch_k=fetch_k,
            mode="hybrid",
            filename=filter_doc,
        )
        t_hybrid = (time.perf_counter() - t0) * 1000.0
        hybrid_top = hybrid_pool[:top_k]

        # 4. Dense + Rerank
        t0 = time.perf_counter()
        dense_reranked = (
            rerank_candidates(q["question"], dense_pool, top_k=top_k)
            if dense_pool
            else []
        )
        t_dense_rr = t_dense + (time.perf_counter() - t0) * 1000.0

        # 5. Hybrid + Rerank
        t0 = time.perf_counter()
        hybrid_reranked = (
            rerank_candidates(q["question"], hybrid_pool, top_k=top_k)
            if hybrid_pool
            else []
        )
        t_hybrid_rr = t_hybrid + (time.perf_counter() - t0) * 1000.0

        stage_outputs: dict[str, tuple[list[dict], float]] = {
            "dense": (dense_top, t_dense),
            "sparse": (sparse_top, t_sparse),
            "hybrid": (hybrid_top, t_hybrid),
            "dense+rerank": (dense_reranked, t_dense_rr),
            "hybrid+rerank": (hybrid_reranked, t_hybrid_rr),
        }

        if include_visual:
            # 6. Visual only (ColQwen2.5 / ColModernVBERT MaxSim)
            t0 = time.perf_counter()
            vis_top = _call_with_retry(
                lambda: search_visual_pages(
                    query=q["question"], top_k=top_k, filename=filter_doc
                ),
                max_attempts=3,
                base_delay=2.0,
            )
            t_visual = (time.perf_counter() - t0) * 1000.0

            # 7. Dense + Visual (RRF without BM25 or reranker)
            t0 = time.perf_counter()
            dense_vis = fuse_pages_rrf(dense_top, vis_top, max_pages=top_k)
            t_dense_vis = max(t_dense, t_visual) + (time.perf_counter() - t0) * 1000.0

            # 8. Hybrid + Visual (RRF without reranker)
            t0 = time.perf_counter()
            hybrid_vis = fuse_pages_rrf(hybrid_top, vis_top, max_pages=top_k)
            t_hybrid_vis = max(t_hybrid, t_visual) + (time.perf_counter() - t0) * 1000.0

            # 9. Dual-branch (Hybrid+Rerank + Visual RRF)
            t0 = time.perf_counter()
            dual_top = fuse_pages_rrf(hybrid_reranked, vis_top, max_pages=top_k)
            t_dual = max(t_hybrid_rr, t_visual) + (time.perf_counter() - t0) * 1000.0

            stage_outputs["visual"] = (vis_top, t_visual)
            stage_outputs["dense+visual"] = (dense_vis, t_dense_vis)
            stage_outputs["hybrid+visual"] = (hybrid_vis, t_hybrid_vis)
            stage_outputs["dual-branch"] = (dual_top, t_dual)

        for label, (hits, lat_ms) in stage_outputs.items():
            rec = _score_hits(q, hits, exp_doc, exp_pages, lat_ms)
            rows_by_mode[label].append(rec)
            per_question_traces[q["id"]][label] = rec

        if idx % 10 == 0 or idx == total:
            elapsed = time.perf_counter() - t_start
            print(f"  [Retrieval] {idx:03d}/{total} questions evaluated ({elapsed:.1f}s)")

    summary: dict[str, dict] = {}
    all_pdfs = sorted({r["expected_doc"] for r in rows_by_mode["hybrid"] if r["expected_doc"]})

    for label in modes:
        rows = rows_by_mode[label]
        summary[label] = {
            "overall": _agg_retrieval(rows),
            "by_type": {
                t: _agg_retrieval([r for r in rows if r["type"] == t])
                for t in ("text", "table", "figure")
            },
            "by_scope": {
                s: _agg_retrieval([r for r in rows if r["scope"] == s])
                for s in ("doc", "all")
            },
            "by_pdf": {
                pdf: _agg_retrieval([r for r in rows if r["expected_doc"] == pdf])
                for pdf in all_pdfs
            },
        }

    return {
        "answerable_count": len(answerable),
        "modes": modes,
        "summary": summary,
        "per_question": per_question_traces,
    }


def print_retrieval_tables(retrieval_res: dict) -> None:
    ret_sum = retrieval_res["summary"]
    modes = retrieval_res["modes"]
    n_ans = retrieval_res["answerable_count"]

    print(f"\n==================== RETRIEVAL ABLATION ({n_ans} Answerable Questions) ====================")
    print(f"{'Stage / Mode':16s} | {'DocHit@5':>8s} | {'Hit@1':>7s} | {'PageHit@5':>9s} | {'Recall@5':>8s} | {'MRR@5':>7s} | {'Avg ms':>7s}")
    print("-" * 78)
    for mode in modes:
        m = ret_sum[mode]["overall"]
        print(
            f"{mode:16s} | {m['doc_hit@5']:8.3f} | {m['hit@1']:7.3f} | "
            f"{m['any_page_hit@5']:9.3f} | {m['page_recall@5']:8.3f} | "
            f"{m['mrr@5']:7.3f} | {m['avg_ms']:7.1f}"
        )

    print("\n--- Breakdown by Modality (MRR@5 / PageHit@5) ---")
    print(f"{'Stage / Mode':16s} | {'TEXT (MRR / Hit@5)':>20s} | {'TABLE (MRR / Hit@5)':>20s} | {'FIGURE (MRR / Hit@5)':>20s}")
    print("-" * 86)
    for mode in modes:
        bt = ret_sum[mode]["by_type"]
        print(
            f"{mode:16s} | "
            f"{bt['text']['mrr@5']:7.3f} / {bt['text']['any_page_hit@5']:<10.3f} | "
            f"{bt['table']['mrr@5']:7.3f} / {bt['table']['any_page_hit@5']:<10.3f} | "
            f"{bt['figure']['mrr@5']:7.3f} / {bt['figure']['any_page_hit@5']:<10.3f}"
        )

    print("\n--- Breakdown by Scope (MRR@5 / PageHit@5 / DocHit@5) ---")
    print(f"{'Stage / Mode':16s} | {'DOC-SCOPED (MRR / Hit@5)':>25s} | {'ALL-CORPUS (MRR / Hit@5 / Doc@5)':>33s}")
    print("-" * 82)
    for mode in modes:
        bs = ret_sum[mode]["by_scope"]
        print(
            f"{mode:16s} | "
            f"{bs['doc']['mrr@5']:7.3f} / {bs['doc']['any_page_hit@5']:<15.3f} | "
            f"{bs['all']['mrr@5']:7.3f} / {bs['all']['any_page_hit@5']:6.3f} / {bs['all']['doc_hit@5']:<13.3f}"
        )

    compare_modes = [m for m in ("hybrid", "hybrid+rerank", "visual", "dual-branch") if m in ret_sum]
    pdfs = sorted(ret_sum["hybrid"]["by_pdf"].keys())
    print("\n--- Breakdown by PDF (MRR@5 / PageHit@5) ---")
    header = f"{'PDF':18s} | {'N':>3s} | " + " | ".join(f"{m:15s}" for m in compare_modes)
    print(header)
    print("-" * len(header))
    for pdf in pdfs:
        n_pdf = ret_sum["hybrid"]["by_pdf"][pdf]["n"]
        cells = []
        for m in compare_modes:
            st = ret_sum[m]["by_pdf"][pdf]
            cells.append(f"{st['mrr@5']:.3f} / {st['any_page_hit@5']:.3f}  ")
        print(f"{pdf:18s} | {n_pdf:3d} | " + " | ".join(cells))


# ---------------------------------------------------------------------------
# 4. Stage 2: End-to-End RAG + Multimodal LLM-as-a-Judge
# ---------------------------------------------------------------------------
def _extract_raw_text(raw_msg) -> str:
    content = getattr(raw_msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def _parse_verdict_json(raw_text: str) -> JudgeVerdict | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        return JudgeVerdict(**json.loads(m.group(0)))
    except Exception:
        return None


def _judge_answer(
    judge_llm,
    q: dict,
    rag_out: dict,
    page_img_map: dict[tuple[str, int], str],
    use_multimodal_judge: bool = True,
) -> dict:
    is_unans = q["type"] == "unanswerable"
    abstained = bool(rag_out.get("abstained", False))

    def _finalize(verdict: JudgeVerdict) -> dict:
        corr = int(verdict.correctness)
        faith = int(verdict.faithfulness)
        if not is_unans and abstained:
            corr = 0
        if is_unans and not abstained:
            corr = 0
        return {
            "correctness": corr,
            "faithfulness": faith,
            "rationale": verdict.rationale.strip(),
            "judge_fallback": False,
        }

    ctx_blocks = []
    for s in rag_out.get("sources", []):
        snippet = _extract_source_text(s)[:650]
        ctx_blocks.append(
            f"[{s['ref_idx']}] ({s['filename']}, p. {s['page_label']}, {s['chunk_type']}): {snippet}"
        )
    ctx_preview = "\n".join(ctx_blocks) or "(No context blocks retrieved)"

    attached_labels: list[str] = rag_out.get("attached_pages") or []
    attached_imgs: list[tuple[str, Path]] = []
    if use_multimodal_judge and attached_labels:
        for lbl in attached_labels:
            fname, _, pstr = lbl.rpartition(":p")
            if fname and pstr.isdigit():
                rel = page_img_map.get((fname, int(pstr)))
                if rel:
                    abs_p = resolve(rel)
                    if abs_p.exists():
                        attached_imgs.append((lbl, abs_p))

    if attached_imgs:
        parts: list[dict] = [
            {
                "type": "text",
                "text": (
                    f"QUESTION: {q['question']}\n"
                    f"IS_UNANSWERABLE: {is_unans}\n"
                    f"REFERENCE ANSWER: {q['reference_answer']}\n\n"
                    f"RETRIEVED CONTEXT:\n{ctx_preview}\n\n"
                    f"ATTACHED PAGE IMAGES ({len(attached_imgs)}): {[x[0] for x in attached_imgs]}\n\n"
                    f"GENERATED ANSWER (abstained={abstained}):\n{rag_out['answer']}"
                ),
            }
        ]
        for lbl, img_path in attached_imgs:
            parts.append({"type": "text", "text": f"[Attached Page: {lbl}]"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_jpeg_data_url(img_path, max_side=1024, quality=80)},
                }
            )

        msgs = [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=parts)]
        try:
            raw_msg = _call_with_retry(lambda: judge_llm.invoke(msgs), max_attempts=2, base_delay=2.0)
            verdict = _parse_verdict_json(_extract_raw_text(raw_msg))
            if verdict is not None:
                return _finalize(verdict)
        except Exception:
            pass

    payload = {
        "question": q["question"],
        "is_unanswerable": is_unans,
        "reference_answer": q["reference_answer"],
        "retrieved_context": ctx_preview,
        "abstained": abstained,
        "generated_answer": rag_out["answer"],
    }
    for method in ("function_calling", "json_mode"):
        try:
            chain = JUDGE_PROMPT | judge_llm.with_structured_output(
                JudgeVerdict, method=method, include_raw=True
            )
            out = _call_with_retry(
                lambda: chain.invoke(payload), max_attempts=2, base_delay=2.0
            )
            parsed = out.get("parsed")
            if parsed is not None and out.get("parsing_error") is None:
                return _finalize(parsed)
        except Exception:
            continue

    try:
        raw_msg = _call_with_retry(
            lambda: (JUDGE_PROMPT | judge_llm).invoke(payload), max_attempts=2
        )
        verdict = _parse_verdict_json(_extract_raw_text(raw_msg))
        if verdict is not None:
            return _finalize(verdict)
    except Exception:
        pass

    if is_unans:
        return {
            "correctness": 2 if abstained else 0,
            "faithfulness": 2 if abstained else 0,
            "rationale": "Fallback abstention check.",
            "judge_fallback": True,
        }
    return {
        "correctness": 0 if abstained else 1,
        "faithfulness": 1,
        "rationale": "Judge structured parse fallback.",
        "judge_fallback": True,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, math.ceil(p * len(xs)) - 1)
    return round(xs[max(0, idx)], 1)


def _load_checkpoint(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    cached: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cached[rec["id"]] = rec
    return cached


def run_e2e_eval(
    questions: list[dict],
    indexed_files: set[str],
    checkpoint_path: Path,
    gen_model: str,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    use_multimodal: bool = True,
    sleep_sec: float = 1.5,
    fresh: bool = False,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if fresh and checkpoint_path.exists():
        checkpoint_path.unlink()

    cached = {} if fresh else _load_checkpoint(checkpoint_path)
    if cached:
        print(f"Resuming E2E eval: loaded {len(cached)}/{len(questions)} cached results from {checkpoint_path}")

    page_img_map = _build_page_image_map() if use_multimodal else {}
    judge_llm = get_llm(model=judge_model, temperature=0.0, max_output_tokens=2048)
    records: list[dict] = []

    for idx, q in enumerate(questions, start=1):
        if q["id"] in cached:
            rec = cached[q["id"]]
            records.append(rec)
            print(
                f"[{idx:03d}/{len(questions)}] {q['id']} (CACHED) -> "
                f"C={rec['correctness']}/2 F={rec['faithfulness']}/2 | abstained={rec['abstained']}"
            )
            continue

        filter_doc = (
            _resolve_doc_name(q["doc"], indexed_files)
            if q.get("scope") == "doc" and q.get("doc")
            else None
        )
        exp_doc = _infer_expected_doc(q, indexed_files)
        exp_pages = {int(p) for p in q.get("expected_pages", [])}
        is_unans = q["type"] == "unanswerable"

        rag = _call_with_retry(
            lambda: answer_query(
                query=q["question"],
                filename=filter_doc,
                model=gen_model,
                use_multimodal=use_multimodal,
            )
        )
        time.sleep(sleep_sec)
        verdict = _judge_answer(
            judge_llm,
            q,
            rag,
            page_img_map=page_img_map,
            use_multimodal_judge=use_multimodal,
        )

        cited_pairs: list[str] = []
        matched_pages: set[int] = set()
        for c in rag["citations"]:
            cited_pairs.append(f"{c['filename']}:p{c['page_label']}")
            doc_ok = (exp_doc is None) or (c["filename"] == exp_doc)
            if doc_ok:
                matched_pages |= _parse_page_label(c["page_label"]) & exp_pages

        exact_cit_hit = bool(matched_pages)
        cit_page_recall = (len(matched_pages) / len(exp_pages)) if exp_pages else 1.0

        rec = {
            "id": q["id"],
            "type": q["type"],
            "scope": q["scope"],
            "expected_doc": exp_doc,
            "expected_pages": sorted(exp_pages),
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "generated_answer": rag["answer"],
            "abstained": rag["abstained"],
            "confidence": rag["confidence"],
            "attached_pages": rag.get("attached_pages", []),
            "parse_fallback": rag["parse_fallback"],
            "judge_fallback": verdict["judge_fallback"],
            "top_rerank_score": rag["top_rerank_score"],
            "cited": cited_pairs,
            "citation_page_hit": (
                bool(rag["abstained"] and len(rag["citations"]) == 0)
                if is_unans
                else exact_cit_hit
            ),
            "citation_page_recall": (
                1.0 if (is_unans and rag["abstained"]) else (0.0 if is_unans else round(cit_page_recall, 4))
            ),
            "correctness": verdict["correctness"],
            "faithfulness": verdict["faithfulness"],
            "judge_rationale": verdict["rationale"],
            "latency_ms": rag["latency_ms"],
            "usage": rag["usage"],
        }
        records.append(rec)

        with checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        status = (
            f"ABSTAIN(C={verdict['correctness']})"
            if rag["abstained"]
            else f"C={verdict['correctness']}/2 F={verdict['faithfulness']}/2"
        )
        print(
            f"[{idx:03d}/{len(questions)}] {q['id']} ({q['type']:12s} | {q['scope']:3s}) -> "
            f"{status:14s} | cit={cited_pairs} | {rag['latency_ms']['total']}ms"
        )
        if idx < len(questions):
            time.sleep(sleep_sec)

    ans_recs = [r for r in records if r["type"] != "unanswerable"]
    unans_recs = [r for r in records if r["type"] == "unanswerable"]

    tp_abstain = sum(1 for r in unans_recs if r["abstained"])
    fp_abstain = sum(1 for r in ans_recs if r["abstained"])

    def _slice_stats(sub: list[dict]) -> dict:
        n = max(len(sub), 1)
        return {
            "n": len(sub),
            "correctness_pct": round(sum(r["correctness"] for r in sub) / (2 * n) * 100, 1),
            "faithfulness_pct": round(sum(r["faithfulness"] for r in sub) / (2 * n) * 100, 1),
            "citation_page_hit_pct": round(sum(1 for r in sub if r["citation_page_hit"]) / n * 100, 1),
            "citation_page_recall_pct": round(sum(r["citation_page_recall"] for r in sub) / n * 100, 1),
            "false_abstention_pct": round(sum(1 for r in sub if r["abstained"]) / n * 100, 1),
        }

    lat_totals = [r["latency_ms"]["total"] for r in records]
    lat_hybrid = [r["latency_ms"]["hybrid"] for r in records]
    lat_visual = [r["latency_ms"].get("visual", 0.0) for r in records]
    lat_rerank = [r["latency_ms"]["rerank"] for r in records]
    lat_llm = [r["latency_ms"]["llm"] for r in records]

    summary = {
        "mode": "multimodal" if use_multimodal else "text_only",
        "generator_model": gen_model,
        "judge_model": judge_model,
        "answerable_overall": _slice_stats(ans_recs),
        "by_type": {
            t: _slice_stats([r for r in ans_recs if r["type"] == t])
            for t in ("text", "table", "figure")
        },
        "by_scope": {
            s: _slice_stats([r for r in ans_recs if r["scope"] == s])
            for s in ("doc", "all")
        },
        "abstention": {
            "unanswerable_total": len(unans_recs),
            "true_abstentions": tp_abstain,
            "abstention_recall_pct": round(tp_abstain / max(len(unans_recs), 1) * 100, 1),
            "false_abstentions_on_answerable": fp_abstain,
            "abstention_precision_pct": round(
                tp_abstain / max(tp_abstain + fp_abstain, 1) * 100, 1
            ),
        },
        "structured_parse_ok_pct": round(
            sum(1 for r in records if not r["parse_fallback"]) / max(len(records), 1) * 100, 1
        ),
        "judge_parse_ok_pct": round(
            sum(1 for r in records if not r.get("judge_fallback", False)) / max(len(records), 1) * 100, 1
        ),
        "latency_ms": {
            "hybrid_p50": _percentile(lat_hybrid, 0.50),
            "visual_p50": _percentile(lat_visual, 0.50),
            "rerank_p50": _percentile(lat_rerank, 0.50),
            "llm_p50": _percentile(lat_llm, 0.50),
            "total_p50": _percentile(lat_totals, 0.50),
            "total_p95": _percentile(lat_totals, 0.95),
            "total_mean": round(statistics.mean(lat_totals), 1),
        },
    }

    return {"summary": summary, "records": records}


# ---------------------------------------------------------------------------
# 5. Markdown Report Writer
# ---------------------------------------------------------------------------
def write_markdown_report(
    out_md: Path,
    tag: str,
    eval_path: Path,
    retrieval_res: dict,
    e2e_res: dict | None,
) -> None:
    ret_sum = retrieval_res["summary"]
    modes = retrieval_res["modes"]
    n_ans = retrieval_res["answerable_count"]

    lines = [
        f"# Scholia — Benchmark Report (`{tag}`)",
        "",
        f"- **Benchmark File:** `{eval_path}` ({n_ans} answerable questions)",
        "",
        f"## 1. Stage 1 — Retrieval Ablation ({n_ans} Answerable Questions)",
        "",
        "| Stage / Mode | Doc Hit@5 | Hit@1 | Any Page Hit@5 | Page Recall@5 | MRR@5 | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in modes:
        m = ret_sum[mode]["overall"]
        lines.append(
            f"| `{mode}` | {m['doc_hit@5']:.3f} | {m['hit@1']:.3f} | "
            f"{m['any_page_hit@5']:.3f} | {m['page_recall@5']:.3f} | {m['mrr@5']:.3f} | {m['avg_ms']:.1f} |"
        )

    lines += [
        "",
        "### Retrieval by Modality (MRR@5 / Page Hit@5)",
        "",
        "| Stage / Mode | Text (`MRR / Hit@5`) | Table (`MRR / Hit@5`) | Figure (`MRR / Hit@5`) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for mode in modes:
        bt = ret_sum[mode]["by_type"]
        lines.append(
            f"| `{mode}` | {bt['text']['mrr@5']:.3f} / {bt['text']['any_page_hit@5']:.3f} | "
            f"{bt['table']['mrr@5']:.3f} / {bt['table']['any_page_hit@5']:.3f} | "
            f"{bt['figure']['mrr@5']:.3f} / {bt['figure']['any_page_hit@5']:.3f} |"
        )

    lines += [
        "",
        "### Retrieval by Scope (MRR@5 / Page Hit@5 / Doc Hit@5)",
        "",
        "| Stage / Mode | Doc-Scoped (`MRR / Hit@5`) | All-Corpus (`MRR / Hit@5 / Doc@5`) |",
        "| :--- | :---: | :---: |",
    ]
    for mode in modes:
        bs = ret_sum[mode]["by_scope"]
        lines.append(
            f"| `{mode}` | {bs['doc']['mrr@5']:.3f} / {bs['doc']['any_page_hit@5']:.3f} | "
            f"{bs['all']['mrr@5']:.3f} / {bs['all']['any_page_hit@5']:.3f} / {bs['all']['doc_hit@5']:.3f} |"
        )

    compare_modes = [m for m in ("hybrid", "hybrid+rerank", "visual", "dual-branch") if m in ret_sum]
    pdfs = sorted(ret_sum["hybrid"]["by_pdf"].keys())
    lines += [
        "",
        "### Retrieval by PDF (MRR@5 / Page Hit@5)",
        "",
        "| PDF | N | " + " | ".join(f"`{m}`" for m in compare_modes) + " |",
        "| :--- | :---: | " + " | ".join(":---:" for _ in compare_modes) + " |",
    ]
    for pdf in pdfs:
        n_pdf = ret_sum["hybrid"]["by_pdf"][pdf]["n"]
        cells = [
            f"{ret_sum[m]['by_pdf'][pdf]['mrr@5']:.3f} / {ret_sum[m]['by_pdf'][pdf]['any_page_hit@5']:.3f}"
            for m in compare_modes
        ]
        lines.append(f"| `{pdf}` | {n_pdf} | " + " | ".join(cells) + " |")

    final_stage = "dual-branch" if "dual-branch" in ret_sum else "hybrid+rerank"
    misses = [
        (qid, trace)
        for qid, trace in retrieval_res["per_question"].items()
        if trace[final_stage]["any_page_hit@5"] == 0
    ]
    lines += [
        "",
        f"### Retrieval Misses on `{final_stage}` ({len(misses)}/{n_ans})",
        "",
    ]
    if not misses:
        lines.append("- None (100% Any Page Hit@5).")
    else:
        for qid, trace in misses:
            fin = trace[final_stage]
            txt_hits = trace["hybrid+rerank"]["top_hits"][:3]
            vis_part = f" | visual={trace['visual']['top_hits'][:3]}" if "visual" in trace else ""
            lines.append(
                f"- **{qid}** (`{fin['type']}`, `{fin['scope']}`, exp `{fin['expected_doc']}` p.{fin['expected_pages']}): "
                f"`{final_stage}`={fin['top_hits'][:3]} | `hybrid+rerank`={txt_hits}{vis_part}"
            )

    if e2e_res is not None:
        e2e_sum = e2e_res["summary"]
        ans = e2e_sum["answerable_overall"]
        abs_m = e2e_sum["abstention"]
        lat = e2e_sum["latency_ms"]

        lines += [
            "",
            "## 2. Stage 2 — End-to-End Generation & Judge Scores",
            "",
            f"- **Mode / Provider / Generator:** `{e2e_sum['mode']}` / `{get_provider()}` / `{e2e_sum['generator_model']}`",
            f"- **Judge Model:** `{e2e_sum['judge_model']}`",
            f"- **Structured Output Clean Parse:** **{e2e_sum['structured_parse_ok_pct']}%** (Judge Clean Parse: **{e2e_sum['judge_parse_ok_pct']}%**)",
            "",
            "| Slice | N | Correctness | Faithfulness | Cit. Page Hit | Cit. Page Recall | False Abstain |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **All Answerable** | {ans['n']} | **{ans['correctness_pct']}%** | **{ans['faithfulness_pct']}%** | **{ans['citation_page_hit_pct']}%** | {ans['citation_page_recall_pct']}% | {ans['false_abstention_pct']}% |",
        ]
        for t in ("text", "table", "figure"):
            s = e2e_sum["by_type"][t]
            lines.append(
                f"| Modality: `{t}` | {s['n']} | {s['correctness_pct']}% | {s['faithfulness_pct']}% | {s['citation_page_hit_pct']}% | {s['citation_page_recall_pct']}% | {s['false_abstention_pct']}% |"
            )
        for sc in ("doc", "all"):
            s = e2e_sum["by_scope"][sc]
            lines.append(
                f"| Scope: `{sc}` | {s['n']} | {s['correctness_pct']}% | {s['faithfulness_pct']}% | {s['citation_page_hit_pct']}% | {s['citation_page_recall_pct']}% | {s['false_abstention_pct']}% |"
            )

        lines += [
            "",
            "### Abstention & Latency",
            f"- **Unanswerable Recall ({abs_m['unanswerable_total']} Qs):** {abs_m['true_abstentions']}/{abs_m['unanswerable_total']} (**{abs_m['abstention_recall_pct']}%**) | **Abstention Precision:** **{abs_m['abstention_precision_pct']}%**",
            f"- **Latency (ms):** hybrid p50 = `{lat['hybrid_p50']}` | visual p50 = `{lat['visual_p50']}` | rerank p50 = `{lat['rerank_p50']}` | llm p50 = `{lat['llm_p50']}` | total p50 = `{lat['total_p50']}` | total p95 = `{lat['total_p95']}`",
            "",
            "## 3. Low-Scoring Questions (`correctness < 2` or `faithfulness < 2`)",
            "",
        ]
        for r in e2e_res["records"]:
            if r["correctness"] < 2 or r["faithfulness"] < 2:
                lines.append(
                    f"- **{r['id']}** (`{r['type']}`, `{r['scope']}`, exp `{r['expected_doc']}` p.{r['expected_pages']}): "
                    f"C={r['correctness']}/2, F={r['faithfulness']}/2, abstained={r['abstained']}, cited={r['cited']} — {r['judge_rationale']}"
                )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pick_eval_file(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Benchmark file not found: {p}")
        return p
    preferred = Path("eval/questions_120.jsonl")
    if preferred.exists():
        return preferred
    jsonl_files = sorted(Path("eval").glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError("No .jsonl benchmark file found inside eval/.")
    return jsonl_files[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scholia Benchmark Runner")
    parser.add_argument(
        "--eval-file",
        type=str,
        default=None,
        help="Path to benchmark .jsonl file (default: eval/questions_120.jsonl if present, else first eval/*.jsonl).",
    )
    parser.add_argument("--tag", type=str, default="colqwen_120", help="Run tag for output/checkpoint files.")
    parser.add_argument("--text-only", action="store_true", help="Disable visual branch and VLM (text-only ablation).")
    parser.add_argument("--retrieval-only", action="store_true", help="Run only Stage 1 retrieval ablation (0 LLM calls).")
    parser.add_argument("--fetch-k", type=int, default=20, help="Candidate fetch_k for dense/sparse/hybrid (default: 20).")
    parser.add_argument("--rerank-pool", type=int, default=12, help="Candidates passed to BGE reranker (default: 12).")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff for retrieval metrics (default: 5).")
    parser.add_argument("--fresh", action="store_true", help="Ignore saved E2E checkpoint for this tag.")
    parser.add_argument("--sleep", type=float, default=1.5, help="Seconds to pause between LLM calls (default: 1.5).")
    args = parser.parse_args()

    use_multimodal = not args.text_only
    gen_model = VLM_MODEL if use_multimodal else DEFAULT_MODEL
    eval_path = _pick_eval_file(args.eval_file)

    questions = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indexed_files = _get_indexed_filenames()
    print(
        f"Loaded {len(questions)} questions from {eval_path} | "
        f"tag={args.tag} | multimodal={use_multimodal} | retrieval_only={args.retrieval_only}"
    )
    print(f"Indexed PDFs in Qdrant: {sorted(indexed_files)}")
    _validate_benchmark_mapping(questions, indexed_files)

    print("\n--- Stage 1: Running Full Retrieval Ablation Ladder ---")
    retrieval_res = run_retrieval_ablation(
        questions,
        indexed_files,
        include_visual=use_multimodal,
        fetch_k=args.fetch_k,
        rerank_pool=args.rerank_pool,
        top_k=args.top_k,
    )
    print_retrieval_tables(retrieval_res)

    checkpoint_path = RESULTS_DIR / f"{args.tag}_checkpoint.jsonl"
    e2e_res = None
    if not args.retrieval_only:
        print(f"\n--- Stage 2: Running End-to-End RAG ({gen_model}) + Judge ({DEFAULT_JUDGE_MODEL}) ---")
        e2e_res = run_e2e_eval(
            questions,
            indexed_files,
            checkpoint_path=checkpoint_path,
            gen_model=gen_model,
            judge_model=DEFAULT_JUDGE_MODEL,
            use_multimodal=use_multimodal,
            sleep_sec=args.sleep,
            fresh=args.fresh,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"{args.tag}_results.json"
    out_md = RESULTS_DIR / f"{args.tag}_summary.md"

    payload = {
        "tag": args.tag,
        "multimodal": use_multimodal,
        "retrieval_only": args.retrieval_only,
        "benchmark_file": str(eval_path),
        "indexed_files": sorted(indexed_files),
        "retrieval_ablation": retrieval_res,
        "e2e_eval": e2e_res,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(out_md, args.tag, eval_path, retrieval_res, e2e_res)

    print("\n" + "=" * 95)
    print(f"Saved full traces -> {out_json}")
    print(f"Saved markdown report -> {out_md}")


if __name__ == "__main__":
    main()