# query/multimodal.py
import base64
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image

from core.llm import get_llm
from ingest.cache import resolve
from ingest.parse import load_doc_json
from ingest.visual_index import search_visual_pages

VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
MAX_VISUAL_PAGES = 3
IMAGE_MAX_SIDE = 1600
JPEG_QUALITY = 85

_DOC_PAGES_CACHE: dict[str, dict[int, str]] = {}

MULTIMODAL_SYSTEM_PROMPT = """You are Scholia, a precision multimodal research assistant.
You are given TWO sources of evidence from the user's documents:
1. Text/Table Context Blocks (extracted text, tables, and figure captions).
2. Full Page Images attached directly to this message (labeled with filename and page number).

STRICT RULES:
1. **Visual Priority on Figures, Tables & Handwriting:** Inspect the attached Page Images directly for plots, axis scales (linear vs. log), marker styles (open vs. filled, color, shape), dashed vs. solid lines/boxes, arrow colors/directions, panel counts, and handwritten notes/tables. If OCR text conflicts with a clear Page Image, trust the Page Image.
2. **Dense Multi-Panel Figures & Plots:** Before answering plot or diagram questions, carefully verify legend symbols (filled vs. open markers), dashed vs. solid elements in every panel, exact axis tick values/curve crossings, significance labels (e.g., gray/insignificant vs. statistically significant), and exact panel headers/counts (`N = ...`). Never swap adjacent panels or guess values.
3. **Quote-First Grounding:** Before answering, populate `evidence` with exact supporting text quotes or concrete visual observations (with `filename:page`) from the provided evidence.
4. **Near-Miss Abstention:** If the question asks for a formula, value, complexity, date, or document detail NOT actually present in the provided Context Blocks or Page Images—even if a closely related symbol or concept appears—you MUST set `"abstained": true` and explain briefly what is missing. Never guess or fill gaps from outside knowledge.
5. **Document Errors & Discrepancies (Do NOT Abstain):** If a question asks what is *actually* shown on a slide/page or asks about a mistake, omission, or formatting discrepancy in the document (e.g., a slide displaying the wrong code or mismatched notation), directly report what is visibly present and set `"abstained": false`. Only abstain when the requested fact truly cannot be determined from the provided text or page images.
6. **Citations:** Cite only the exact `(filename, page_label)` pairs (using numeric page labels like `5` or `5-6`) that directly support your answer. If `"abstained": true`, return `"citations": []`.

Return ONLY a valid JSON object matching this exact schema (no markdown commentary outside the JSON):
{
  "evidence": ["<exact quote or visual observation with filename:page>"],
  "abstained": false,
  "answer": "<concise, direct, technically accurate answer>",
  "citations": [{"filename": "<filename>", "page_label": 1}]
}"""


def _page_image_lookup(doc_id: str, page_no: int) -> str | None:
    """Resolve a page's relative image_path from cached doc.json."""
    if not doc_id:
        return None
    if doc_id not in _DOC_PAGES_CACHE:
        try:
            doc_data = load_doc_json(doc_id)
            _DOC_PAGES_CACHE[doc_id] = {
                int(p["page_no"]): p["image_path"]
                for p in doc_data.get("pages", [])
                if p.get("image_path")
            }
        except Exception:
            _DOC_PAGES_CACHE[doc_id] = {}
    return _DOC_PAGES_CACHE[doc_id].get(int(page_no))


def _encode_jpeg_data_url(
    img_path: Path, max_side: int = IMAGE_MAX_SIDE, quality: int = JPEG_QUALITY
) -> str:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            im = im.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_text(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def _parse_json_response(raw: str) -> dict:
    """Parse JSON safely even if wrapped in <think> blocks or markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(candidate[start : end + 1])
            if isinstance(data, dict) and "answer" in data:
                return data
        except json.JSONDecodeError:
            pass

    return {
        "evidence": [],
        "abstained": cleaned.lower().startswith("insufficient evidence"),
        "answer": cleaned,
        "citations": [],
    }


def fuse_pages_rrf(
    text_chunks: list[dict],
    visual_hits: list[dict],
    max_pages: int = MAX_VISUAL_PAGES,
    rrf_k: int = 3,
    w_text: float = 1.0,
    w_visual: float = 1.8,
    guarantee_top_visual: bool = True,
) -> list[dict]:
    """
    Weighted Reciprocal Rank Fusion over page-level ranks from `text_chunks`
    (expanding multi-page chunks across page_no..page_end) and visual MaxSim
    `visual_hits`, returning up to `max_pages` unique pages.
    """
    pages: dict[tuple[str, int], dict] = {}

    # 1. Text-branch page ranks (expand multi-page chunks with 1/sqrt(span) weight)
    seen_text: set[tuple[str, int]] = set()
    text_rank = 0
    for ch in text_chunks:
        pl = ch.get("payload", ch)
        fname = pl.get("filename")
        p_start = pl.get("page_no")
        p_end = pl.get("page_end") or p_start
        doc_id = pl.get("doc_id")
        if not fname or p_start is None:
            continue

        p_start, p_end = int(p_start), int(p_end)
        if p_end < p_start:
            p_end = p_start

        span_pages = list(range(p_start, p_end + 1))
        unseen = [p for p in span_pages if (str(fname), p) not in seen_text]
        if not unseen:
            continue

        text_rank += 1
        span_weight = w_text / (len(span_pages) ** 0.5)

        for pno in unseen:
            key = (str(fname), pno)
            seen_text.add(key)
            entry = pages.setdefault(
                key,
                {
                    "doc_id": doc_id,
                    "filename": str(fname),
                    "page_no": pno,
                    "image_path": _page_image_lookup(doc_id, pno) if doc_id else None,
                    "rrf_score": 0.0,
                    "text_rank": None,
                    "visual_rank": None,
                    "sources": [],
                },
            )
            entry["rrf_score"] += span_weight / (rrf_k + text_rank)
            entry["text_rank"] = text_rank
            if "text" not in entry["sources"]:
                entry["sources"].append("text")

    # 2. Visual-branch page ranks (ColQwen2.5 / ColModernVBERT MaxSim)
    top_visual_key: tuple[str, int] | None = None
    for v_idx, vh in enumerate(visual_hits, start=1):
        fname = vh.get("filename")
        pno = vh.get("page_no")
        if not fname or pno is None:
            continue
        key = (str(fname), int(pno))
        vrank = int(vh.get("visual_rank") or v_idx)
        if top_visual_key is None:
            top_visual_key = key

        entry = pages.setdefault(
            key,
            {
                "doc_id": vh.get("doc_id"),
                "filename": str(fname),
                "page_no": int(pno),
                "image_path": vh.get("image_path"),
                "rrf_score": 0.0,
                "text_rank": None,
                "visual_rank": None,
                "sources": [],
            },
        )
        if not entry["image_path"] and vh.get("image_path"):
            entry["image_path"] = vh["image_path"]
        entry["rrf_score"] += w_visual / (rrf_k + vrank)
        entry["visual_rank"] = vrank
        if "visual" not in entry["sources"]:
            entry["sources"].append("visual")

    # Keep only pages with an existing PNG on disk; tie-break in favor of visual_rank
    valid = [
        p for p in pages.values()
        if p.get("image_path") and resolve(p["image_path"]).exists()
    ]
    valid.sort(
        key=lambda x: (
            -x["rrf_score"],
            x["visual_rank"] if x["visual_rank"] is not None else 9999,
            x["text_rank"] if x["text_rank"] is not None else 9999,
        )
    )
    selected = valid[:max_pages]

    # Ensure #1 visual page is always included when max_pages >= 2
    if (
        guarantee_top_visual
        and top_visual_key is not None
        and max_pages >= 2
        and all((p["filename"], p["page_no"]) != top_visual_key for p in selected)
    ):
        top_v = pages.get(top_visual_key)
        if top_v and top_v.get("image_path") and resolve(top_v["image_path"]).exists():
            selected = selected[: max_pages - 1] + [top_v]

    return selected


def retrieve_dual_branch(
    question: str,
    text_retriever: Callable[[str], list[dict]] | None = None,
    visual_top_k: int = 5,
    max_pages: int = MAX_VISUAL_PAGES,
    filename: str | None = None,
) -> dict:
    """Run text hybrid retrieval and visual page search in parallel."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        vis_fut = pool.submit(
            search_visual_pages, question, top_k=visual_top_k, filename=filename
        )
        txt_fut = pool.submit(text_retriever, question) if text_retriever else None

        visual_hits = vis_fut.result()
        text_chunks = txt_fut.result() if txt_fut else []

    fused_pages = fuse_pages_rrf(text_chunks, visual_hits, max_pages=max_pages)
    return {
        "text_chunks": text_chunks,
        "visual_hits": visual_hits,
        "selected_pages": fused_pages,
        "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _format_context_blocks(text_chunks: list[dict]) -> str:
    if not text_chunks:
        return "(No text chunks provided — rely on the attached Page Images.)"
    blocks = []
    for i, ch in enumerate(text_chunks, start=1):
        pl = ch.get("payload", ch)
        fname = pl.get("filename", "unknown")
        pno = pl.get("page_no", "?")
        pend = pl.get("page_end") or pno
        page_lbl = f"{pno}" if pno == pend else f"{pno}-{pend}"
        sec = pl.get("section_title") or "General"
        ctype = pl.get("chunk_type", "text")
        body = (pl.get("parent_text") or pl.get("text") or "").strip()
        blocks.append(
            f"[Block {i} | {fname} | Page {page_lbl} | {ctype} | {sec}]\n{body}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_multimodal(
    question: str,
    text_chunks: list[dict] | None = None,
    selected_pages: list[dict] | None = None,
    model: str = VLM_MODEL,
    max_attempts: int = 3,
) -> dict:
    """Generate a grounded multimodal answer from text chunks + full-page images."""
    text_chunks = text_chunks or []
    selected_pages = selected_pages or []

    content_parts: list[dict] = [
        {
            "type": "text",
            "text": (
                f"QUESTION:\n{question}\n\n"
                f"TEXT / TABLE CONTEXT BLOCKS:\n{_format_context_blocks(text_chunks)}\n\n"
                f"ATTACHED FULL PAGE IMAGES ({len(selected_pages)}):"
            ),
        }
    ]

    attached_meta = []
    for idx, p in enumerate(selected_pages, start=1):
        abs_img = resolve(p["image_path"])
        if not abs_img.exists():
            continue
        content_parts.append(
            {
                "type": "text",
                "text": f"[Page Image {idx}: {p['filename']}, Page {p['page_no']}]",
            }
        )
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_jpeg_data_url(abs_img)},
            }
        )
        attached_meta.append(f"{p['filename']}:p{p['page_no']}")

    llm = get_llm(model=model, temperature=0.1, max_output_tokens=1536)
    messages = [
        SystemMessage(content=MULTIMODAL_SYSTEM_PROMPT),
        HumanMessage(content=content_parts),
    ]

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    raw = ""
    for attempt in range(1, max_attempts + 1):
        try:
            raw = _extract_text(llm.invoke(messages))
            break
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(2.5 * attempt)
    else:
        assert last_exc is not None
        raise last_exc

    gen_ms = round((time.perf_counter() - t0) * 1000, 1)
    parsed = _parse_json_response(raw)

    abstained = bool(parsed.get("abstained", False))
    citations = [] if abstained else (parsed.get("citations") or [])

    return {
        "answer": str(parsed.get("answer", "")).strip(),
        "abstained": abstained,
        "evidence": parsed.get("evidence") or [],
        "citations": citations,
        "attached_pages": attached_meta,
        "generation_ms": gen_ms,
        "model": model,
    }