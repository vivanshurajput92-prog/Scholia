# ingest/parse.py
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (
    DoclingDocument,
    ImageRefMode,
    PictureItem,
    SectionHeaderItem,
    TableItem,
)

from ingest.cache import FIGURES_DIR, doc_dir, doc_id_for, make_doc_dirs, resolve
from ingest.render import render_pages

_converter = None

_FIG_NUM_RE = re.compile(
    r"\b(?:fig(?:ure)?\.?)\s*([A-Za-z]?\d+(?:\.\d+)?[a-zA-Z]?)", re.IGNORECASE
)
_TAB_NUM_RE = re.compile(
    r"\b(?:table|tab\.?)\s*([A-Za-z]?\d+(?:\.\d+)?[a-zA-Z]?)", re.IGNORECASE
)


def _extract_number(pattern: re.Pattern, caption: str) -> str | None:
    if not caption:
        return None
    m = pattern.search(caption)
    return m.group(1) if m else None


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_converter() -> DocumentConverter:
    global _converter
    if _converter is None:
        opts = PdfPipelineOptions()
        opts.do_ocr = True                   # selective OCR: native text when present, RapidOCR on scans
        opts.do_formula_enrichment = False   # very slow on CPU
        opts.generate_picture_images = True  # needed for figure crops
        opts.images_scale = 2.0
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
    return _converter


def parse_to_docling(pdf_path: str | Path, doc_id: str, force: bool = False) -> DoclingDocument:
    """Parse with Docling once; afterwards reload the lightweight cached docling.json."""
    base = doc_dir(doc_id)
    base.mkdir(parents=True, exist_ok=True)
    json_path = base / "docling.json"

    if json_path.exists() and not force:
        return DoclingDocument.load_from_json(json_path)

    doc = get_converter().convert(str(pdf_path)).document
    tmp = base / "docling.tmp.json"
    doc.save_as_json(tmp, image_mode=ImageRefMode.PLACEHOLDER)  # strips multi-MB base64 PNGs
    os.replace(tmp, json_path)
    return doc


def _bbox(prov, doc: DoclingDocument) -> list[float]:
    """Normalized [left, top, right, bottom] in [0, 1], top-left origin."""
    size = doc.pages[prov.page_no].size
    b = prov.bbox.to_top_left_origin(size.height)
    return [
        round(b.l / size.width, 4),
        round(b.t / size.height, 4),
        round(b.r / size.width, 4),
        round(b.b / size.height, 4),
    ]


def extract_elements(doc: DoclingDocument, doc_id: str) -> list[dict]:
    """Map Docling items to our canonical element schema, in reading order, 1-based pages."""
    fig_dir = FIGURES_DIR / doc_id
    fig_dir.mkdir(parents=True, exist_ok=True)

    elements: list[dict] = []
    fig_count: dict[int, int] = {}
    fig_by_ref: dict[str, dict] = {}

    for item, _level in doc.iterate_items(traverse_pictures=True):
        if not item.prov:
            continue
        prov = item.prov[0]
        parent_ref = item.parent.cref if getattr(item, "parent", None) else ""
        label = str(item.label.value) if getattr(item, "label", None) else "text"

        # 1. Skip captions already extracted onto their parent PictureItem / TableItem
        if label == "caption" and parent_ref.startswith(("#/pictures/", "#/tables/")):
            continue

        # 2. Fold OCR text inside diagrams into the parent figure's ocr_text
        if parent_ref in fig_by_ref:
            frag = (getattr(item, "text", "") or getattr(item, "orig", "") or "").strip()
            if frag:
                existing = fig_by_ref[parent_ref]["ocr_text"]
                fig_by_ref[parent_ref]["ocr_text"] = f"{existing} {frag}".strip()
            continue

        base = {"idx": len(elements), "page_no": prov.page_no, "bbox": _bbox(prov, doc)}

        if isinstance(item, PictureItem):
            n = fig_count.get(prov.page_no, 0) + 1
            fig_count[prov.page_no] = n
            fname = f"fig_p{prov.page_no:03d}_{n:02d}.png"
            fpath = fig_dir / fname
            img = item.get_image(doc)
            if img is not None:
                img.save(fpath)
            image_path = f"figures/{doc_id}/{fname}" if fpath.exists() else None

            caption = item.caption_text(doc).strip()
            el = {
                **base,
                "type": "figure",
                "figure_number": _extract_number(_FIG_NUM_RE, caption),
                "caption": caption,
                "ocr_text": "",
                "image_path": image_path,
            }
            elements.append(el)
            fig_by_ref[item.self_ref] = el

        elif isinstance(item, TableItem):
            caption = item.caption_text(doc).strip()
            elements.append({
                **base,
                "type": "table",
                "table_number": _extract_number(_TAB_NUM_RE, caption),
                "caption": caption,
                "markdown": item.export_to_markdown(doc=doc),
            })

        elif isinstance(item, SectionHeaderItem):
            text = (getattr(item, "text", "") or getattr(item, "orig", "") or "").strip()
            if text:
                elements.append({
                    **base,
                    "type": "section_header",
                    "level": item.level,
                    "text": text,
                })

        else:
            # Fallback to `orig` rescues formula blocks when do_formula_enrichment=False
            text = (getattr(item, "text", "") or getattr(item, "orig", "") or "").strip()
            if text:
                elements.append({
                    **base,
                    "type": "text",
                    "label": label,
                    "text": text,
                })

    return elements


def load_doc_json(doc_id: str) -> dict:
    """Load the canonical cached doc.json for a document."""
    with open(doc_dir(doc_id) / "doc.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _is_cache_complete(doc_json_path: Path) -> bool:
    if not doc_json_path.exists():
        return False
    try:
        with open(doc_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pages = data.get("pages", [])
        if not pages or any(not resolve(p["image_path"]).exists() for p in pages):
            return False
        for el in data.get("elements", []):
            if el.get("type") == "figure" and el.get("image_path"):
                if not resolve(el["image_path"]).exists():
                    return False
        return True
    except (OSError, json.JSONDecodeError, KeyError):
        return False


def ingest_pdf(pdf_path: str | Path, force: bool = False) -> tuple[dict, bool]:
    """
    Full Day 2 ingestion with content-hash deduplication.
    Returns (doc_data, from_cache).
    """
    pdf_path = Path(pdf_path)
    doc_id = doc_id_for(pdf_path)
    make_doc_dirs(doc_id)
    doc_json_path = doc_dir(doc_id) / "doc.json"

    if not force and _is_cache_complete(doc_json_path):
        return load_doc_json(doc_id), True

    pages = render_pages(pdf_path, doc_id)
    doc = parse_to_docling(pdf_path, doc_id, force=force)
    elements = extract_elements(doc, doc_id)

    doc_data = {
        "schema_version": 1,
        "doc_id": doc_id,
        "filename": pdf_path.name,
        "num_pages": len(pages),
        "pages": pages,
        "elements": elements,
    }
    _write_json_atomic(doc_json_path, doc_data)
    return doc_data, False