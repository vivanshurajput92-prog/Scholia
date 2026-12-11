# eval/run_eval.py
import argparse
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from core.llm import DEFAULT_MODEL, get_llm, get_provider
from ingest.index import TEXT_COLLECTION, ensure_text_collection, get_client
from query.answer import answer_query
from query.hybrid import RetrievalMode, retrieve_hybrid
from query.rerank import rerank_candidates

DEFAULT_JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
RESULTS_DIR = Path("eval/results")
CHECKPOINT_PATH = RESULTS_DIR / "day5_e2e_checkpoint.jsonl"


# ---------------------------------------------------------------------------
# 1. LLM-as-a-Judge Schema & Prompt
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
            "2 = every claim in generated_answer is strictly supported by retrieved_context; "
            "1 = minor unsupported extrapolation; "
            "0 = relies on outside knowledge or contradicts retrieved_context."
        ),
    )
    rationale: str = Field(
        description="1-2 concise sentences explaining the correctness and faithfulness scores."
    )


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict, impartial academic benchmark evaluator for a RAG system.\n"
        "Return a JSON verdict with integer fields `correctness` (0-2), `faithfulness` (0-2), and string `rationale`.\n"
        "Rules:\n"
        "1. Score `correctness` against `REFERENCE ANSWER` (accept equivalent notation, minor rounding, and concise phrasing if all key facts/numbers are present).\n"
        "2. Score `faithfulness` strictly against `RETRIEVED CONTEXT` (penalize any fact not grounded in the retrieved context).\n"
        "3. If `IS_UNANSWERABLE` is true: score correctness=2 and faithfulness=2 ONLY if `ABSTAINED` is true and no outside answer was leaked; otherwise score 0 for both.",
    ),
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


def _resolve_doc_name(doc: str | None, indexed_files: set[str]) -> str | None:
    if not doc:
        return None
    if doc in indexed_files:
        return doc
    stem = Path(doc).stem.lower()
    for f in sorted(indexed_files):
        f_stem = Path(f).stem.lower()
        if f_stem == stem or stem.startswith(f_stem) or f_stem.startswith(stem):
            return f
    return doc


def _infer_expected_doc(row: dict, indexed_files: set[str]) -> str | None:
    if row.get("doc"):
        return _resolve_doc_name(row["doc"], indexed_files)
    if row.get("type") == "unanswerable":
        return None

    q = (row.get("question", "") + " " + row.get("reference_answer", "")).lower()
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
            "linked-list push",
            "pop diagrams",
            "pointer links",
        )
    ):
        return _resolve_doc_name("notes03.pdf", indexed_files)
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
            "bar models b1",
            "model b1",
        )
    ):
        return _resolve_doc_name("research01.pdf", indexed_files)
    if any(
        k in q
        for k in (
            "michelson",
            "glass slab",
            "fringe",
            "569.56",
            "1.64",
            "least count",
            "micrometer calibration",
        )
    ):
        return _resolve_doc_name("messy01.pdf", indexed_files)
    if any(
        k in q
        for k in (
            "he-ne",
            "632.8",
            "ti:al2o3",
            "nd:glass",
            "argon",
            "co2",
            "two-mirror",
            "sphere",
            "divergence",
            "l_sat/d_a",
            "800.0 nm",
        )
    ):
        return _resolve_doc_name("notes02_2.pdf", indexed_files)
    if any(
        k in q
        for k in (
            "gain length",
            "l_g",
            "pumping flux",
            "r_u",
            "end region",
            "radiative decay",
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
        if q["type"] == "unanswerable":
            continue
        if q.get("scope") == "doc" and q.get("doc"):
            resolved = _resolve_doc_name(q["doc"], indexed_files)
            if resolved not in indexed_files:
                missing_docs.append(f"{q['id']}:{q['doc']}->{resolved}")
        exp = _infer_expected_doc(q, indexed_files)
        if not exp or exp not in indexed_files:
            unresolved_exp.append(f"{q['id']}->{exp}")

    if missing_docs:
        print(f"WARNING: Doc-scoped questions with unmatched filename in Qdrant: {missing_docs}")
    if unresolved_exp:
        print(f"WARNING: Answerable questions with unresolved expected_doc: {unresolved_exp}")


# ---------------------------------------------------------------------------
# 3. Stage 1: Retrieval-Only Ablation (dense vs sparse vs hybrid vs rerank)
# ---------------------------------------------------------------------------
def run_retrieval_ablation(questions: list[dict], indexed_files: set[str]) -> dict:
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    configs: list[tuple[str, RetrievalMode, bool]] = [
        ("dense", "dense", False),
        ("sparse", "sparse", False),
        ("hybrid", "hybrid", False),
        ("hybrid+rerank", "hybrid", True),
    ]

    summary: dict[str, dict] = {}
    per_question_traces: dict[str, dict] = {q["id"]: {} for q in answerable}

    for label, mode, use_rerank in configs:
        rows_metrics: list[dict] = []
        for q in answerable:
            filter_doc = (
                _resolve_doc_name(q["doc"], indexed_files)
                if q.get("scope") == "doc" and q.get("doc")
                else None
            )
            exp_doc = _infer_expected_doc(q, indexed_files)
            exp_pages = {int(p) for p in q.get("expected_pages", [])}

            pool_k = 20 if use_rerank else 5
            hits = retrieve_hybrid(
                query=q["question"],
                top_k=pool_k,
                fetch_k=20,
                mode=mode,
                filename=filter_doc,
            )
            if use_rerank and hits:
                hits = rerank_candidates(q["question"], hits, top_k=5)
            else:
                hits = hits[:5]

            doc_hit = 0
            page_hits: set[int] = set()
            first_rr = 0.0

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

            page_recall = (len(page_hits) / len(exp_pages)) if exp_pages else 1.0
            any_page_hit = 1 if page_hits else 0

            rec = {
                "id": q["id"],
                "type": q["type"],
                "scope": q["scope"],
                "expected_doc": exp_doc,
                "expected_pages": sorted(exp_pages),
                "doc_hit@5": doc_hit,
                "any_page_hit@5": any_page_hit,
                "page_recall@5": round(page_recall, 4),
                "mrr@5": round(first_rr, 4),
                "top_hits": [
                    f"{h.get('filename')}:p{h.get('page_no')}" for h in hits[:3]
                ],
            }
            rows_metrics.append(rec)
            per_question_traces[q["id"]][label] = rec

        def _agg(subset: list[dict]) -> dict:
            n = max(len(subset), 1)
            return {
                "n": len(subset),
                "doc_hit@5": round(sum(r["doc_hit@5"] for r in subset) / n, 4),
                "any_page_hit@5": round(sum(r["any_page_hit@5"] for r in subset) / n, 4),
                "page_recall@5": round(sum(r["page_recall@5"] for r in subset) / n, 4),
                "mrr@5": round(sum(r["mrr@5"] for r in subset) / n, 4),
            }

        summary[label] = {
            "overall": _agg(rows_metrics),
            "by_type": {
                t: _agg([r for r in rows_metrics if r["type"] == t])
                for t in ("text", "table", "figure")
            },
            "by_scope": {
                s: _agg([r for r in rows_metrics if r["scope"] == s])
                for s in ("doc", "all")
            },
        }

    return {"summary": summary, "per_question": per_question_traces}


# ---------------------------------------------------------------------------
# 4. Stage 2: End-to-End RAG + LLM-as-a-Judge (with Retries & Checkpointing)
# ---------------------------------------------------------------------------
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


def _judge_answer(judge_llm, q: dict, rag_out: dict) -> dict:
    is_unans = q["type"] == "unanswerable"
    abstained = bool(rag_out.get("abstained", False))

    def _finalize(verdict: JudgeVerdict) -> dict:
        corr = int(verdict.correctness)
        faith = int(verdict.faithfulness)
        if not is_unans and abstained:
            corr = 0  # Wrong abstention on an answerable question is never correct
        if is_unans and not abstained:
            corr = 0  # Unanswerable questions must set abstained=True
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

    # Plain-text JSON extraction fallback before deterministic fallback
    try:
        raw_msg = _call_with_retry(
            lambda: (JUDGE_PROMPT | judge_llm).invoke(payload), max_attempts=2
        )
        raw_text = _extract_raw_text(raw_msg)
        m = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            verdict = JudgeVerdict(**obj)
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
    gen_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    sleep_sec: float = 1.5,
    fresh: bool = False,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if fresh and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    cached = {} if fresh else _load_checkpoint(CHECKPOINT_PATH)
    if cached:
        print(f"Resuming E2E eval: loaded {len(cached)}/{len(questions)} cached results from {CHECKPOINT_PATH}")

    judge_llm = get_llm(model=judge_model, temperature=0.0, max_output_tokens=512)
    records: list[dict] = []

    for idx, q in enumerate(questions, start=1):
        if q["id"] in cached:
            rec = cached[q["id"]]
            records.append(rec)
            print(
                f"[{idx:02d}/{len(questions)}] {q['id']} (CACHED) -> "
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
            )
        )
        time.sleep(sleep_sec)
        verdict = _judge_answer(judge_llm, q, rag)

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

        with CHECKPOINT_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        status = (
            f"ABSTAIN(C={verdict['correctness']})"
            if rag["abstained"]
            else f"C={verdict['correctness']}/2 F={verdict['faithfulness']}/2"
        )
        print(
            f"[{idx:02d}/{len(questions)}] {q['id']} ({q['type']:12s} | {q['scope']:3s}) -> "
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
    lat_rerank = [r["latency_ms"]["rerank"] for r in records]
    lat_llm = [r["latency_ms"]["llm"] for r in records]

    summary = {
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
    retrieval_res: dict,
    e2e_res: dict | None,
) -> None:
    ret_sum = retrieval_res["summary"]
    lines = [
        "# Scholia — Day 5 Text-Only RAG Baseline Report",
        "",
        "## 1. Stage 1 — Retrieval Ablation (30 Answerable Questions)",
        "",
        "| Mode | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for mode in ("dense", "sparse", "hybrid", "hybrid+rerank"):
        m = ret_sum[mode]["overall"]
        lines.append(
            f"| `{mode}` | {m['doc_hit@5']:.3f} | {m['any_page_hit@5']:.3f} | {m['page_recall@5']:.3f} | {m['mrr@5']:.3f} |"
        )

    lines += [
        "",
        "### Retrieval (`hybrid+rerank`) by Question Type",
        "",
        "| Modality | N | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in ("text", "table", "figure"):
        m = ret_sum["hybrid+rerank"]["by_type"][t]
        lines.append(
            f"| `{t}` | {m['n']} | {m['doc_hit@5']:.3f} | {m['any_page_hit@5']:.3f} | {m['page_recall@5']:.3f} | {m['mrr@5']:.3f} |"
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
            f"- **Provider / Generator:** `{get_provider()}` / `{e2e_sum['generator_model']}`",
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
            f"- **Unanswerable Recall (q31–q33):** {abs_m['true_abstentions']}/{abs_m['unanswerable_total']} (**{abs_m['abstention_recall_pct']}%**) | **Abstention Precision:** **{abs_m['abstention_precision_pct']}%**",
            f"- **Latency (ms):** hybrid p50 = `{lat['hybrid_p50']}` | rerank p50 = `{lat['rerank_p50']}` | llm p50 = `{lat['llm_p50']}` | total p50 = `{lat['total_p50']}` | total p95 = `{lat['total_p95']}`",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Scholia Day 5 Benchmark Runner")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only Stage 1 retrieval ablation (0 LLM calls).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any saved E2E checkpoint and run all 33 questions from scratch.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="Seconds to pause between LLM calls (default: 1.5).",
    )
    args = parser.parse_args()

    jsonl_files = sorted(Path("eval").glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError("No .jsonl benchmark file found inside eval/.")
    eval_path = jsonl_files[0]

    questions = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indexed_files = _get_indexed_filenames()
    print(f"Loaded {len(questions)} questions from {eval_path}")
    print(f"Indexed PDFs in Qdrant: {sorted(indexed_files)}")
    _validate_benchmark_mapping(questions, indexed_files)

    print("\n--- Stage 1: Running Retrieval Ablation (dense / sparse / hybrid / hybrid+rerank) ---")
    retrieval_res = run_retrieval_ablation(questions, indexed_files)
    for mode, data in retrieval_res["summary"].items():
        m = data["overall"]
        print(
            f"  {mode:14s} | DocHit@5={m['doc_hit@5']:.3f} | PageHit@5={m['any_page_hit@5']:.3f} "
            f"| PageRecall@5={m['page_recall@5']:.3f} | MRR@5={m['mrr@5']:.3f}"
        )

    e2e_res = None
    if not args.retrieval_only:
        print(f"\n--- Stage 2: Running End-to-End RAG ({DEFAULT_MODEL}) + Judge ({DEFAULT_JUDGE_MODEL}) ---")
        e2e_res = run_e2e_eval(
            questions,
            indexed_files,
            gen_model=DEFAULT_MODEL,
            judge_model=DEFAULT_JUDGE_MODEL,
            sleep_sec=args.sleep,
            fresh=args.fresh,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "day5_baseline.json"
    out_md = RESULTS_DIR / "day5_summary.md"

    payload = {
        "benchmark_file": str(eval_path),
        "indexed_files": sorted(indexed_files),
        "retrieval_ablation": retrieval_res,
        "e2e_eval": e2e_res,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(out_md, retrieval_res, e2e_res)

    print("\n" + "=" * 95)
    print(out_md.read_text(encoding="utf-8"))
    print(f"Saved full traces -> {out_json}")
    print(f"Saved markdown report -> {out_md}")


if __name__ == "__main__":
    main()