# ingest/vision.py
import argparse
import base64
import io
import json
import os
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from PIL import Image

from core.llm import get_llm
from ingest.cache import doc_dir, doc_id_for, resolve
from ingest.parse import ingest_pdf, load_doc_json

VISION_MODEL = os.getenv(
    "VISION_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)

MIN_FIG_PX = 90
MIN_FIG_BBOX_AREA = 0.015
MAX_ASPECT_RATIO = 18.0

FIGURE_PROMPT = """You are indexing a technical figure cropped from an academic or engineering document for a retrieval system.

Document: {filename} | Page: {page_no} | Section: {section_title}
Existing caption: {caption}

INSTRUCTIONS:
- If this image is purely decorative (a logo, blank box, divider bar, watermark, or generic clip-art with no technical information), reply with ONLY the single word: SKIP
- Otherwise, write a dense, objective, information-rich summary (under 300 words) so a retrieval system can match exact visual details:
  1. **Type & Overview:** State whether it is a plot/chart, schematic/diagram, flowchart, table-image, or multi-panel figure.
  2. **Axes, Scales & Legends (for plots):** Give exact X/Y axis titles, units, tick ranges, and explicitly specify **linear** vs. **logarithmic** scale. List every legend entry with its color, marker shape, filled vs. open style, or dashed vs. solid line style.
  3. **Layout, Colors & Labels (for diagrams/flowcharts):** Transcribe all text inside boxes/nodes verbatim, specify box/arrow colors and styles (e.g., dashed vs. solid), arrow directions, and spatial positions (top/bottom/left/right).
  4. **Key Values & Trends:** Report exact printed numbers, panel labels, empty/missing panels, counts, grayed-out values, peaks/dips, and notable threshold crossings.
- Never guess illegible text; mark unclear symbols as [unclear]."""


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_vision_json(doc_id: str) -> dict:
    """Load cached figure vision summaries for a document."""
    path = doc_dir(doc_id) / "vision.json"
    if not path.exists():
        return {"figures": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _bbox_area(bbox: list[float] | None) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(
        0.0, float(bbox[3]) - float(bbox[1])
    )


def _encode_png_data_url(img_path: Path, max_side: int = 1600) -> str:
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
        im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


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


def _invoke_vlm(llm, img_path: Path, prompt: str, max_attempts: int = 3) -> str:
    data_url = _encode_png_data_url(img_path)
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    )
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = llm.invoke([message])
            return _extract_text(resp)
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait = 3.0 * (2 ** (attempt - 1))
                print(f"    [retry {attempt}/{max_attempts - 1}] {type(exc).__name__}: waiting {wait:.1f}s...")
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _page_sections_map(elements: list[dict]) -> dict[int, str]:
    sec_by_page: dict[int, str] = {}
    current = ""
    for el in elements:
        pno = int(el["page_no"])
        if el["type"] == "section_header":
            htxt = (el.get("text") or "").strip()
            if htxt:
                current = htxt
        sec_by_page.setdefault(pno, current)
        if current:
            sec_by_page[pno] = current
    return sec_by_page


def select_figure_crops(doc_data: dict) -> list[dict]:
    """Select all non-trivial Docling PictureItem crops from doc.json."""
    elements = doc_data.get("elements", [])
    sec_by_page = _page_sections_map(elements)
    targets: list[dict] = []

    for el in elements:
        if el.get("type") != "figure":
            continue
        rel_img = el.get("image_path")
        if not rel_img:
            continue
        abs_img = resolve(rel_img)
        if not abs_img.exists():
            continue

        cap = (el.get("caption") or "").strip()
        area = _bbox_area(el.get("bbox"))
        with Image.open(abs_img) as im:
            w, h = im.size
        aspect = max(w / max(h, 1), h / max(w, 1))

        if not cap and (
            w < MIN_FIG_PX
            or h < MIN_FIG_PX
            or area < MIN_FIG_BBOX_AREA
            or aspect > MAX_ASPECT_RATIO
        ):
            continue

        pno = int(el["page_no"])
        targets.append({
            "image_path": rel_img,
            "page_no": pno,
            "caption": cap,
            "section_title": sec_by_page.get(pno, ""),
            "size": f"{w}x{h}",
            "area": round(area, 3),
        })

    return targets


def enrich_document_figures(
    pdf_path: str | Path,
    model: str = VISION_MODEL,
    sleep_sec: float = 1.6,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    """Summarize all selected Docling figure crops for one PDF and cache to vision.json."""
    pdf_path = Path(pdf_path)
    doc_id = doc_id_for(pdf_path)
    doc_json = doc_dir(doc_id) / "doc.json"
    doc_data = load_doc_json(doc_id) if doc_json.exists() else ingest_pdf(pdf_path)[0]
    filename = doc_data["filename"]

    targets = select_figure_crops(doc_data)
    vision_path = doc_dir(doc_id) / "vision.json"

    if vision_path.exists() and not force:
        cache = load_vision_json(doc_id)
        cache.setdefault("figures", {})
    else:
        cache = {
            "schema_version": 1,
            "doc_id": doc_id,
            "filename": filename,
            "model": model,
            "figures": {},
        }

    pending = [f for f in targets if f["image_path"] not in cache["figures"]]
    print(f"[{filename}] figures={len(targets)} (pending {len(pending)})")

    if dry_run:
        if targets:
            print(
                "  crops:",
                [f"p{f['page_no']}({f['size']},a={f['area']})" for f in targets],
            )
        return cache

    if not pending:
        print(f"  -> All figure summaries already cached at {vision_path}")
        return cache

    llm = get_llm(model=model, temperature=0.1, max_output_tokens=1024)

    for idx, f in enumerate(pending, start=1):
        img_path = resolve(f["image_path"])
        prompt = FIGURE_PROMPT.format(
            filename=filename,
            page_no=f["page_no"],
            section_title=f["section_title"] or "General",
            caption=f["caption"] or "(none)",
        )
        t0 = time.perf_counter()
        desc = _invoke_vlm(llm, img_path, prompt)
        ms = (time.perf_counter() - t0) * 1000
        is_skip = desc.strip().upper().startswith("SKIP")
        cache["figures"][f["image_path"]] = {
            "page_no": f["page_no"],
            "status": "skipped_decorative" if is_skip else "ok",
            "description": "" if is_skip else desc,
        }
        _write_json_atomic(vision_path, cache)
        print(
            f"  [{idx}/{len(pending)}] p.{f['page_no']} ({f['size']}) -> "
            f"{'SKIP' if is_skip else f'{len(desc)} chars'} ({ms:.0f}ms)"
        )
        if idx < len(pending):
            time.sleep(sleep_sec)

    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Scholia Day 6 Figure Vision Summarizer")
    parser.add_argument("--pdf", type=str, default=None, help="Single PDF path.")
    parser.add_argument("--pdf-dir", type=str, default="data/pdfs", help="Directory of PDFs.")
    parser.add_argument("--model", type=str, default=VISION_MODEL)
    parser.add_argument("--sleep", type=float, default=1.6)
    parser.add_argument("--force", action="store_true", help="Re-summarize cached figures.")
    parser.add_argument("--dry-run", action="store_true", help="List selected figure crops (0 API calls).")
    args = parser.parse_args()

    pdfs = [Path(args.pdf)] if args.pdf else sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {args.pdf or args.pdf_dir}.")

    print(f"Vision model: {args.model} | PDFs: {[p.name for p in pdfs]}")
    for pdf in pdfs:
        enrich_document_figures(
            pdf,
            model=args.model,
            sleep_sec=args.sleep,
            force=args.force,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()