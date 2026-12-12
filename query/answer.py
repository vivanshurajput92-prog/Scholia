# query/answer.py
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate

from core.llm import DEFAULT_MODEL, get_llm
from ingest.visual_index import search_visual_pages
from query.context import DEFAULT_MAX_CONTEXT_TOKENS, assemble_context
from query.hybrid import RetrievalMode, retrieve_hybrid
from query.multimodal import (
    MAX_VISUAL_PAGES,
    VLM_MODEL,
    answer_multimodal,
    fuse_pages_rrf,
)
from query.rerank import rerank_candidates
from query.schemas import GroundedAnswer

LOW_CONFIDENCE_THRESHOLD = 0.05

SYSTEM_PROMPT = """You are Scholia, a strictly grounded document Q&A assistant.
Return your response following the GroundedAnswer schema.

STRICT GROUNDING RULES:
1. QUOTE BEFORE ANSWERING: First populate `evidence_quote` by copying the exact text, formula, or table entry from the Context Blocks that directly answers the question. If the Context Blocks do not explicitly contain the requested formula, value, definition, or rule, you MUST write `evidence_quote="NONE"`.
2. NEAR-MISS ABSTENTION: Mentioning a symbol, term, or topic by name is NOT enough. If the specific requested formula, number, complexity, date, or condition is not explicitly written in the Context Blocks, set `evidence_quote="NONE"`, `abstained=true`, `confidence="low"`, and `citations=[]`. NEVER supply textbook, standard, or pretraining knowledge.
3. STRICT CONTEXT BOUNDARY: Every number, symbol, and claim in `answer` must come directly from the Context Blocks—zero outside knowledge or extrapolation.
4. COMPLETE CITATIONS: Populate `citations` with EVERY Context Block (`ref_idx`) used. Never invent a `ref_idx` absent from the Context Blocks.
5. INLINE CITATIONS: Write 1-3 clear, complete sentences in `answer` and cite every factual claim inline as [filename, p. X] (or [filename, p. X-Y]). Do not use bare [1] numbers.
6. VERBATIM PRECISION: Preserve equations, units, uncertainties, parameter names, and identifiers verbatim."""

HUMAN_PROMPT = """CONTEXT BLOCKS:
{context}
{confidence_note}
QUESTION:
{question}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", HUMAN_PROMPT),
])

_REFUSAL_MARKERS = (
    "insufficient evidence",
    "do not contain",
    "does not contain",
    "not mentioned in the provided",
    "not provided in the context",
    "no information about",
)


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


def _normalize_page_label(raw_label: object) -> str:
    """Normalize labels like 'Page 5', 'p. 5', or '5 - 6' into '5' or '5-6'."""
    s = str(raw_label or "").strip()
    m = re.search(r"(\d+\s*[-–]\s*\d+|\d+)", s)
    if not m:
        return s
    return re.sub(r"\s*[-–]\s*", "-", m.group(1))


def _verify_citations(parsed: GroundedAnswer, sources: list[dict]) -> list[dict]:
    """Validate LLM citations against actual retrieved sources and snap metadata to ground truth."""
    if parsed.abstained:
        return []

    by_idx = {s["ref_idx"]: s for s in sources}
    verified: list[dict] = []
    seen_idx: set[int] = set()

    for cit in parsed.citations:
        if cit.ref_idx not in by_idx or cit.ref_idx in seen_idx:
            continue
        seen_idx.add(cit.ref_idx)
        src = by_idx[cit.ref_idx]
        verified.append({
            "ref_idx": cit.ref_idx,
            "filename": src["filename"],
            "page_label": src["page_label"],
            "section_title": src["section_title"],
            "chunk_type": src["chunk_type"],
            "evidence_note": cit.evidence_note.strip(),
        })
    return verified


def _verify_multimodal_citations(
    raw_citations: list[dict],
    sources: list[dict],
    selected_pages: list[dict],
) -> list[dict]:
    """Snap VLM citations to retrieved text sources or attached MaxSim/RRF page images."""
    allowed: dict[tuple[str, str], dict] = {}
    for s in sources:
        fname = str(s["filename"]).strip()
        plabel = _normalize_page_label(s["page_label"])
        allowed[(fname, plabel)] = {
            "ref_idx": s.get("ref_idx"),
            "filename": fname,
            "page_label": str(s["page_label"]),
            "section_title": s.get("section_title", ""),
            "chunk_type": s.get("chunk_type", "text"),
            "evidence_note": "",
        }
    for p in selected_pages:
        fname = str(p["filename"]).strip()
        plabel = _normalize_page_label(p["page_no"])
        allowed.setdefault(
            (fname, plabel),
            {
                "ref_idx": None,
                "filename": fname,
                "page_label": str(p["page_no"]),
                "section_title": "",
                "chunk_type": "page_image",
                "evidence_note": "",
            },
        )

    verified: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for c in raw_citations or []:
        if not isinstance(c, dict):
            continue
        fname = str(c.get("filename", "")).strip()
        plabel = _normalize_page_label(c.get("page_label", ""))
        key = (fname, plabel)
        if key in allowed and key not in seen:
            seen.add(key)
            verified.append(dict(allowed[key]))
            continue
        # Match single page inside a multi-page text span like "5-6"
        for (afname, aplabel), meta in allowed.items():
            if afname == fname and "-" in aplabel:
                lo, _, hi = aplabel.partition("-")
                if plabel.isdigit() and lo.isdigit() and hi.isdigit():
                    if int(lo) <= int(plabel) <= int(hi) and (afname, aplabel) not in seen:
                        seen.add((afname, aplabel))
                        verified.append(dict(meta))
                        break
    return verified


def _enforce_abstention_consistency(
    parsed: GroundedAnswer, verified_citations: list[dict]
) -> tuple[GroundedAnswer, list[dict]]:
    """
    Prevent self-contradictory outputs where the model has no quote/citations
    or writes a refusal message while leaving abstained=False.
    """
    quote_norm = (parsed.evidence_quote or "").strip().upper()
    ans_lower = (parsed.answer or "").strip().lower()

    no_quote = quote_norm == "NONE" or quote_norm.startswith("NONE ") or quote_norm.startswith("NONE.")
    no_citations = len(verified_citations) == 0
    refusal_text = any(marker in ans_lower for marker in _REFUSAL_MARKERS)

    if parsed.abstained or no_quote or no_citations or refusal_text:
        reason = (
            parsed.abstention_reason
            or (parsed.answer if refusal_text else None)
            or "the retrieved passages do not explicitly state the requested information."
        ).strip()
        parsed.abstained = True
        parsed.abstention_reason = reason
        parsed.citations = []
        parsed.confidence = "low"
        return parsed, []

    return parsed, verified_citations


def _format_final_answer(parsed: GroundedAnswer) -> str:
    """Enforce clean abstention wording so parametric knowledge can never leak on abstained queries."""
    if parsed.abstained:
        reason = (
            parsed.abstention_reason
            or "the retrieved passages do not contain enough information to answer this question."
        ).strip()
        if reason.lower().startswith("insufficient evidence"):
            return reason
        return f"Insufficient evidence in the provided documents: {reason}"
    return parsed.answer.strip()


def _invoke_structured(llm, payload: dict) -> tuple[GroundedAnswer, dict, bool]:
    """
    Invoke structured generation with resilient fallbacks:
    function_calling -> json_mode -> plain text.
    """
    usage = {"input_tokens": None, "output_tokens": None}
    last_err: Exception | None = None

    for method in ("function_calling", "json_mode"):
        try:
            chain = ANSWER_PROMPT | llm.with_structured_output(
                GroundedAnswer, method=method, include_raw=True
            )
            out = chain.invoke(payload)
            raw_msg = out.get("raw")
            meta = getattr(raw_msg, "usage_metadata", None) or {}
            usage["input_tokens"] = meta.get("input_tokens")
            usage["output_tokens"] = meta.get("output_tokens")

            parsed = out.get("parsed")
            if parsed is not None and out.get("parsing_error") is None:
                return parsed, usage, False
        except Exception as exc:
            last_err = exc
            continue

    raw_msg = (ANSWER_PROMPT | llm).invoke(payload)
    meta = getattr(raw_msg, "usage_metadata", None) or {}
    usage["input_tokens"] = meta.get("input_tokens")
    usage["output_tokens"] = meta.get("output_tokens")
    raw_text = _extract_raw_text(raw_msg)
    inferred_abstain = (not raw_text) or any(
        m in raw_text.lower() for m in _REFUSAL_MARKERS
    )
    parsed = GroundedAnswer(
        evidence_quote="NONE" if inferred_abstain else raw_text[:200],
        abstained=inferred_abstain,
        abstention_reason=(
            f"structured fallback ({type(last_err).__name__})"
            if (inferred_abstain and last_err)
            else None
        ),
        citations=[],
        answer=raw_text or "Insufficient evidence in the provided documents.",
        confidence="low",
    )
    return parsed, usage, True


def answer_query(
    query: str,
    top_k: int = 5,
    fetch_k: int = 20,
    rerank_pool: int = 12,
    mode: RetrievalMode = "hybrid",
    filename: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
    use_reranker: bool = True,
    use_parent: bool = True,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    model: str | None = None,
    use_multimodal: bool = True,
    visual_top_k: int = 5,
    max_visual_pages: int = MAX_VISUAL_PAGES,
) -> dict:
    """
    End-to-end Scholia RAG pipeline:
    Dual-branch (Hybrid Text RRF + ColModernVBERT Visual MaxSim)
    -> Cross-Encoder Rerank -> RRF Page Fusion -> Grounded VLM / LLM Generation.
    """
    t_start = time.perf_counter()
    active_model = model or (VLM_MODEL if use_multimodal else DEFAULT_MODEL)

    # 1. Dual-branch retrieval (parallel on remote QDRANT_URL; sequential on local Qdrant to avoid file-lock races)
    t0 = time.perf_counter()
    pool_k = max(rerank_pool, top_k) if use_reranker else top_k
    visual_hits: list[dict] = []
    ms_visual = 0.0

    def _run_text():
        return retrieve_hybrid(
            query=query,
            top_k=pool_k,
            fetch_k=fetch_k,
            mode=mode,
            filename=filename,
            chunk_types=chunk_types,
            include_references=include_references,
        )

    def _run_visual():
        tv = time.perf_counter()
        hits = search_visual_pages(query=query, top_k=visual_top_k, filename=filename)
        return hits, (time.perf_counter() - tv) * 1000

    if use_multimodal and os.getenv("QDRANT_URL"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            txt_fut = pool.submit(_run_text)
            vis_fut = pool.submit(_run_visual)
            candidates = txt_fut.result()
            visual_hits, ms_visual = vis_fut.result()
    elif use_multimodal:
        candidates = _run_text()
        visual_hits, ms_visual = _run_visual()
    else:
        candidates = _run_text()
    ms_hybrid = (time.perf_counter() - t0) * 1000

    # 2. Cross-encoder reranking on text candidates
    t1 = time.perf_counter()
    selected = (
        rerank_candidates(query, candidates, top_k=top_k)
        if (use_reranker and candidates)
        else candidates[:top_k]
    )
    ms_rerank = (time.perf_counter() - t1) * 1000

    # 3. Context assembly & dual-branch page fusion
    t2 = time.perf_counter()
    context_str, sources = assemble_context(
        selected,
        max_context_tokens=max_context_tokens,
        use_parent=use_parent,
    )
    selected_pages = (
        fuse_pages_rrf(selected, visual_hits, max_pages=max_visual_pages)
        if use_multimodal
        else []
    )
    ms_context = (time.perf_counter() - t2) * 1000

    top_score = (
        float(selected[0].get("rerank_score", 1.0))
        if (selected and use_reranker)
        else (1.0 if selected else 0.0)
    )
    low_confidence = (not selected and not selected_pages) or (
        use_reranker and not selected_pages and top_score < LOW_CONFIDENCE_THRESHOLD
    )

    # 4. Generation (Multimodal VLM vs. Text-only Structured LLM)
    t3 = time.perf_counter()
    parse_fallback = False
    usage = {"model": active_model, "input_tokens": None, "output_tokens": None}
    attached_pages: list[str] = []

    if not context_str and not selected_pages:
        abstained = True
        abstention_reason = "no matching passages or pages were retrieved."
        confidence = "low"
        verified_citations = []
        final_answer = f"Insufficient evidence in the provided documents: {abstention_reason}"
    elif use_multimodal:
        mm_res = answer_multimodal(
            question=query,
            text_chunks=selected,
            selected_pages=selected_pages,
            model=active_model,
        )
        attached_pages = mm_res.get("attached_pages", [])
        raw_ans = mm_res.get("answer", "").strip()
        abstained = bool(mm_res.get("abstained", False))
        verified_citations = (
            []
            if abstained
            else _verify_multimodal_citations(
                mm_res.get("citations", []), sources, selected_pages
            )
        )
        refusal_text = any(m in raw_ans.lower() for m in _REFUSAL_MARKERS)

        # Fallback: if the VLM answered confidently from attached MaxSim/RRF pages
        # but omitted or misformatted `citations`, attribute the top attached page
        # instead of turning a valid answer into a false abstention.
        if not abstained and not refusal_text and not verified_citations and selected_pages:
            verified_citations = [
                {
                    "ref_idx": None,
                    "filename": str(p["filename"]),
                    "page_label": str(p["page_no"]),
                    "section_title": "",
                    "chunk_type": "page_image",
                    "evidence_note": "auto-attributed from attached visual page",
                }
                for p in selected_pages[:1]
            ]

        if abstained or refusal_text or not verified_citations:
            abstained = True
            abstention_reason = raw_ans or "insufficient evidence in the retrieved passages and page images."
            verified_citations = []
            confidence = "low"
            final_answer = (
                abstention_reason
                if abstention_reason.lower().startswith("insufficient evidence")
                else f"Insufficient evidence in the provided documents: {abstention_reason}"
            )
        else:
            abstention_reason = None
            confidence = "high" if len(mm_res.get("evidence") or []) > 0 else "medium"
            final_answer = raw_ans
    else:
        confidence_note = (
            "\nNOTE: Retrieval confidence is very low. Unless an exact verbatim quote "
            "directly answers the question, set evidence_quote='NONE' and abstained=true.\n"
            if low_confidence
            else ""
        )
        llm = get_llm(model=active_model)
        payload = {
            "context": context_str,
            "confidence_note": confidence_note,
            "question": query,
        }
        parsed, token_usage, parse_fallback = _invoke_structured(llm, payload)
        usage.update(token_usage)
        verified_citations = _verify_citations(parsed, sources)
        parsed, verified_citations = _enforce_abstention_consistency(
            parsed, verified_citations
        )
        abstained = parsed.abstained
        abstention_reason = parsed.abstention_reason
        confidence = parsed.confidence
        final_answer = _format_final_answer(parsed)

    ms_llm = (time.perf_counter() - t3) * 1000
    ms_total = (time.perf_counter() - t_start) * 1000

    trace = [
        {
            "chunk_id": h.get("chunk_id"),
            "filename": h.get("filename"),
            "page_no": h.get("page_no"),
            "page_end": h.get("page_end"),
            "chunk_type": h.get("chunk_type"),
            "section_title": h.get("section_title"),
            "dense_rank": h.get("dense_rank"),
            "sparse_rank": h.get("sparse_rank"),
            "rrf_rank": h.get("rrf_rank"),
            "rerank_rank": h.get("rerank_rank"),
            "rerank_score": (
                round(float(h["rerank_score"]), 4) if "rerank_score" in h else None
            ),
            "rerank_logit": (
                round(float(h["rerank_logit"]), 3) if "rerank_logit" in h else None
            ),
        }
        for h in selected
    ]

    return {
        "query": query,
        "answer": final_answer,
        "abstained": abstained,
        "abstention_reason": abstention_reason,
        "confidence": confidence,
        "citations": verified_citations,
        "attached_pages": attached_pages,
        "parse_fallback": parse_fallback,
        "low_confidence": low_confidence,
        "top_rerank_score": round(top_score, 4),
        "sources": sources,
        "retrieval_trace": trace,
        "visual_trace": visual_hits,
        "usage": usage,
        "latency_ms": {
            "hybrid": round(ms_hybrid, 1),
            "visual": round(ms_visual, 1),
            "rerank": round(ms_rerank, 1),
            "context": round(ms_context, 1),
            "llm": round(ms_llm, 1),
            "total": round(ms_total, 1),
        },
    }