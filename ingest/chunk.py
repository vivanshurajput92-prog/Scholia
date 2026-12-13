# ingest/chunk.py
import json
import os
import re
import uuid
from pathlib import Path

from ingest.cache import doc_dir, doc_id_for
from ingest.parse import load_doc_json
from ingest.vision import load_vision_json

TARGET_CHILD_TOKENS = 320
MAX_CHILD_TOKENS = 380
OVERLAP_TOKENS = 50
SLIDE_FLUSH_MIN_TOKENS = 20
PORTRAIT_PAGE_FLUSH_MIN_TOKENS = 80
MAX_PARENT_TOKENS = 950
MIN_FIGURE_OCR_CHARS = 15

_TOK_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_REF_HEADER_RE = re.compile(r"^(?:\d+\.?\s*)?(?:references|bibliography)\s*$", re.IGNORECASE)
_POST_REF_HEADER_RE = re.compile(r"^(?:appendix|supplementary)\b", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Conservative WordPiece-style token estimate (handles math/code punctuation)."""
    if not text:
        return 0
    return int(len(_TOK_RE.findall(text)) * 1.15)


def make_chunk_id(doc_id: str, chunk_type: str, key: str) -> str:
    """Deterministic UUIDv5 string (valid Qdrant point ID, idempotent across re-runs)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"scholia:{doc_id}:{chunk_type}:{key}"))


def _format_embed_text(filename: str, section_title: str, page_no: int, page_end: int, text: str) -> str:
    page_str = f"{page_no}" if page_no == page_end else f"{page_no}-{page_end}"
    sec = section_title or "General"
    return f"Document: {filename} | Section: {sec} | Page: {page_str}\n{text}"


def _compact_markdown_table(md: str) -> str:
    """Shrink Docling's wide dash/space padding so BGE doesn't waste tokens on formatting."""
    lines = []
    for line in md.splitlines():
        if line.strip().startswith("|"):
            cells = [re.sub(r"-{4,}", "---", c.strip()) for c in line.strip().strip("|").split("|")]
            lines.append("| " + " | ".join(cells) + " |")
        else:
            lines.append(line)
    return "\n".join(lines)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _split_long_text(text: str, label: str, max_tokens: int) -> list[str]:
    """Split a single oversized text/code/vision element cleanly while keeping small ones intact."""
    if estimate_tokens(text) <= max_tokens:
        return [text]

    parts = text.splitlines() if label in ("code", "vision") else _SENT_SPLIT_RE.split(text)
    joiner = "\n" if label in ("code", "vision") else " "
    pieces: list[str] = []
    buf: list[str] = []
    buf_toks = 0

    for part in parts:
        part = part.strip()
        if not part:
            continue
        ptoks = estimate_tokens(part)
        if ptoks > max_tokens:
            if buf:
                pieces.append(joiner.join(buf))
                buf, buf_toks = [], 0
            words = part.split()
            wbuf, wtoks = [], 0
            for w in words:
                wt = estimate_tokens(w)
                if wbuf and wtoks + wt > max_tokens:
                    pieces.append(" ".join(wbuf))
                    wbuf, wtoks = [w], wt
                else:
                    wbuf.append(w)
                    wtoks += wt
            if wbuf:
                pieces.append(" ".join(wbuf))
            continue

        if buf and buf_toks + ptoks > max_tokens:
            pieces.append(joiner.join(buf))
            buf, buf_toks = [part], ptoks
        else:
            buf.append(part)
            buf_toks += ptoks

    if buf:
        pieces.append(joiner.join(buf))
    return pieces or [text]


def _build_parent_text(units: list[dict], start: int, end: int) -> str:
    """Expand outward from units[start:end] within the same section up to MAX_PARENT_TOKENS."""
    left, right = start, end
    total = sum(u["tokens"] for u in units[left:right])

    while True:
        can_left = left > 0 and (total + units[left - 1]["tokens"] <= MAX_PARENT_TOKENS)
        can_right = right < len(units) and (total + units[right]["tokens"] <= MAX_PARENT_TOKENS)
        if not can_left and not can_right:
            break
        if can_left:
            left -= 1
            total += units[left]["tokens"]
        if can_right and (total + units[right]["tokens"] <= MAX_PARENT_TOKENS):
            total += units[right]["tokens"]
            right += 1

    return "\n\n".join(u["text"] for u in units[left:right])


def _flush_text_section(
    raw_elements: list[dict],
    doc_id: str,
    filename: str,
    section_title: str,
    is_slides: bool,
    is_references: bool,
) -> list[dict]:
    """Convert one logical section's text elements into parent-linked child chunks."""
    if not raw_elements:
        return []

    units: list[dict] = []
    for el in raw_elements:
        txt = (el.get("text") or "").strip()
        if not txt:
            continue
        label = el.get("label", "text")
        for piece in _split_long_text(txt, label, MAX_CHILD_TOKENS):
            units.append({
                "idx": el["idx"],
                "page_no": el["page_no"],
                "text": piece,
                "tokens": estimate_tokens(piece),
            })

    if not units:
        return []

    chunks: list[dict] = []
    n = len(units)
    start = 0
    sub_idx = 0

    while start < n:
        end = start
        toks = 0
        flush_reason = "end"

        while end < n:
            u = units[end]
            if (
                is_slides
                and end > start
                and u["page_no"] != units[end - 1]["page_no"]
                and toks >= SLIDE_FLUSH_MIN_TOKENS
            ):
                flush_reason = "slide_break"
                break

            if (
                not is_slides
                and not is_references
                and end > start
                and u["page_no"] != units[end - 1]["page_no"]
                and toks >= PORTRAIT_PAGE_FLUSH_MIN_TOKENS
            ):
                flush_reason = "page_break"
                break

            if end > start and toks + u["tokens"] > TARGET_CHILD_TOKENS:
                flush_reason = "size"
                break

            toks += u["tokens"]
            end += 1

        if end == start:
            end = start + 1  # guarantee forward progress

        slice_units = units[start:end]
        child_text = "\n\n".join(u["text"] for u in slice_units)
        parent_text = _build_parent_text(units, start, end)
        elem_indices = list(dict.fromkeys(u["idx"] for u in slice_units))
        page_no = slice_units[0]["page_no"]
        page_end = slice_units[-1]["page_no"]
        embed_text = _format_embed_text(filename, section_title, page_no, page_end, child_text)

        key = f"{elem_indices[0]}-{elem_indices[-1]}-{sub_idx}"
        chunks.append({
            "chunk_id": make_chunk_id(doc_id, "text", key),
            "doc_id": doc_id,
            "filename": filename,
            "chunk_type": "text",
            "page_no": page_no,
            "page_end": page_end,
            "section_title": section_title,
            "text": child_text,
            "parent_text": parent_text,
            "embed_text": embed_text,
            "token_count": estimate_tokens(embed_text),
            "element_indices": elem_indices,
            "bbox": None,
            "image_path": None,
            "ref_number": None,
            "is_references": is_references,
            "has_vision_summary": False,
        })
        sub_idx += 1

        if end >= n:
            break

        if flush_reason == "size" and not is_references:
            ov_start = end
            ov_toks = 0
            while ov_start > start + 1 and ov_toks + units[ov_start - 1]["tokens"] <= OVERLAP_TOKENS:
                ov_start -= 1
                ov_toks += units[ov_start]["tokens"]
            start = ov_start if ov_start > start else end
        else:
            start = end

    return chunks


def chunk_document(doc_data: dict, vision_data: dict | None = None) -> list[dict]:
    """Build canonical text, table, and vision-enriched figure chunks from doc.json."""
    doc_id: str = doc_data["doc_id"]
    filename: str = doc_data["filename"]
    pages: list[dict] = doc_data.get("pages", [])
    elements: list[dict] = doc_data.get("elements", [])

    vdata = vision_data if vision_data is not None else load_vision_json(doc_id)
    vision_figures: dict = vdata.get("figures", {})

    is_slides = bool(pages) and (pages[0]["width"] > pages[0]["height"])

    chunks: list[dict] = []
    text_buf: list[dict] = []
    header_parts: list[str] = []
    header_page: int | None = None

    current_section = ""
    last_content_section = ""
    in_references = False
    consumed_indices: set[int] = set()

    def _flush_pending_text() -> None:
        nonlocal text_buf
        if text_buf:
            chunks.extend(
                _flush_text_section(
                    text_buf,
                    doc_id=doc_id,
                    filename=filename,
                    section_title=current_section,
                    is_slides=is_slides,
                    is_references=in_references,
                )
            )
            text_buf = []

    for i, el in enumerate(elements):
        idx = el["idx"]
        if idx in consumed_indices:
            continue

        etype = el["type"]
        page_no = int(el["page_no"])

        if etype == "section_header":
            _flush_pending_text()
            htext = (el.get("text") or "").strip()
            if not htext:
                continue

            if _REF_HEADER_RE.match(htext):
                in_references = True
                header_parts = [htext]
                header_page = page_no
            else:
                if in_references and _POST_REF_HEADER_RE.match(htext):
                    in_references = False
                if header_parts and header_page == page_no and not text_buf:
                    header_parts.append(htext)
                else:
                    header_parts = [htext]
                    header_page = page_no

            current_section = " > ".join(header_parts)
            if not in_references:
                last_content_section = current_section
            continue

        header_parts = []
        header_page = None

        if etype == "text":
            text_buf.append(el)

        elif etype == "table":
            md = _compact_markdown_table((el.get("markdown") or "").strip())
            if not md:
                continue
            cap = (el.get("caption") or "").strip()
            elem_indices = [idx]

            if not cap and i + 1 < len(elements):
                nxt = elements[i + 1]
                nxt_txt = (nxt.get("text") or "").strip()
                has_more_text_on_page = any(
                    e["page_no"] == page_no and e["type"] == "text"
                    for e in elements[i + 2 :]
                )
                if (
                    nxt["page_no"] == page_no
                    and nxt["type"] == "text"
                    and nxt.get("label") == "text"
                    and 0 < len(nxt_txt) <= 120
                    and not has_more_text_on_page
                ):
                    cap = nxt_txt
                    consumed_indices.add(nxt["idx"])
                    elem_indices.append(nxt["idx"])

            if cap and not md.lower().startswith(cap[:40].lower()):
                body = f"{cap}\n\n{md}"
            else:
                body = md

            sec = last_content_section if in_references else current_section
            embed_text = _format_embed_text(filename, sec, page_no, page_no, body)
            chunks.append({
                "chunk_id": make_chunk_id(doc_id, "table", str(idx)),
                "doc_id": doc_id,
                "filename": filename,
                "chunk_type": "table",
                "page_no": page_no,
                "page_end": page_no,
                "section_title": sec,
                "text": body,
                "parent_text": body,
                "embed_text": embed_text,
                "token_count": estimate_tokens(embed_text),
                "element_indices": elem_indices,
                "bbox": el.get("bbox"),
                "image_path": None,
                "ref_number": el.get("table_number"),
                "is_references": False,
                "has_vision_summary": False,
            })

        elif etype == "figure":
            cap = (el.get("caption") or "").strip()
            ocr = (el.get("ocr_text") or "").strip()
            fig_num = el.get("figure_number")
            img_path = el.get("image_path")

            v_entry = vision_figures.get(img_path) if img_path else None
            v_status = (v_entry or {}).get("status")
            v_desc = ((v_entry or {}).get("description") or "").strip() if v_status == "ok" else ""

            # Drop decorative uncaptioned graphics; keep any figure with caption, OCR, or VLM summary
            if v_status == "skipped_decorative" and not cap:
                continue
            if not cap and len(ocr) < MIN_FIGURE_OCR_CHARS and not v_desc:
                continue

            parts: list[str] = []
            if fig_num and not cap.lower().startswith("fig"):
                parts.append(f"Figure {fig_num}.")
            if cap:
                parts.append(cap)
            if v_desc:
                parts.append(f"Visual description:\n{v_desc}")
            if ocr and (not v_desc or len(ocr) <= 300):
                parts.append(f"Figure labels/text: {ocr}")
            body = "\n\n".join(parts).strip()

            sec = last_content_section if in_references else current_section
            pieces = _split_long_text(body, "vision", MAX_CHILD_TOKENS)
            key_base = img_path or str(idx)

            for sub_idx, piece in enumerate(pieces):
                key = key_base if len(pieces) == 1 else f"{key_base}:p{sub_idx}"
                embed_text = _format_embed_text(filename, sec, page_no, page_no, piece)
                chunks.append({
                    "chunk_id": make_chunk_id(doc_id, "figure", key),
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_type": "figure",
                    "page_no": page_no,
                    "page_end": page_no,
                    "section_title": sec,
                    "text": piece,
                    "parent_text": body,
                    "embed_text": embed_text,
                    "token_count": estimate_tokens(embed_text),
                    "element_indices": [idx],
                    "bbox": el.get("bbox"),
                    "image_path": img_path,
                    "ref_number": fig_num,
                    "is_references": False,
                    "has_vision_summary": bool(v_desc),
                })

    _flush_pending_text()
    return chunks


def build_and_save_chunks(pdf_path: str | Path) -> list[dict]:
    """Load doc.json + optional vision.json for one PDF, generate chunks, and cache chunks.json."""
    doc_id = doc_id_for(pdf_path)
    doc_data = load_doc_json(doc_id)
    vision_data = load_vision_json(doc_id)
    chunks = chunk_document(doc_data, vision_data=vision_data)

    out_path = doc_dir(doc_id) / "chunks.json"
    _write_json_atomic(
        out_path,
        {
            "schema_version": 2,
            "doc_id": doc_id,
            "filename": doc_data["filename"],
            "num_chunks": len(chunks),
            "vision_enriched_chunks": sum(1 for c in chunks if c.get("has_vision_summary")),
            "chunks": chunks,
        },
    )
    return chunks


def load_chunks_json(doc_id: str) -> list[dict]:
    """Reload cached chunks for a document."""
    with open(doc_dir(doc_id) / "chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)["chunks"]