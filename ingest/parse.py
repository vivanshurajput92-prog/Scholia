# ingest/parse.py
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, PictureItem, SectionHeaderItem, TableItem

from ingest.cache import FIGURES_DIR, doc_dir

_converter = None


def get_converter() -> DocumentConverter:
    global _converter
    if _converter is None:
        opts = PdfPipelineOptions()
        opts.do_ocr = False                  # digital PDFs have a text layer
        opts.do_formula_enrichment = False   # very slow on CPU
        opts.generate_picture_images = True  # needed for figure crops
        opts.images_scale = 2.0
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
    return _converter


def parse_to_docling(pdf_path: str | Path, doc_id: str, force: bool = False) -> DoclingDocument:
    """Parse with Docling once; afterwards reload the saved JSON instead of re-parsing."""
    base = doc_dir(doc_id)
    base.mkdir(parents=True, exist_ok=True)
    json_path = base / "docling.json"

    if json_path.exists() and not force:
        return DoclingDocument.load_from_json(json_path)

    doc = get_converter().convert(str(pdf_path)).document
    tmp = base / "docling.tmp.json"
    doc.save_as_json(tmp)
    os.replace(tmp, json_path)               # atomic: never a half-written cache
    return doc


def _bbox(prov, doc) -> list[float]:
    """[left, top, right, bottom] in PDF points, top-left origin (matches page images)."""
    page_h = doc.pages[prov.page_no].size.height
    b = prov.bbox.to_top_left_origin(page_h)
    return [round(b.l, 1), round(b.t, 1), round(b.r, 1), round(b.b, 1)]


def extract_elements(doc: DoclingDocument, doc_id: str) -> list[dict]:
    """Map Docling items to our element schema, in reading order, 1-based pages."""
    fig_dir = FIGURES_DIR / doc_id
    fig_dir.mkdir(parents=True, exist_ok=True)

    elements: list[dict] = []
    fig_count: dict[int, int] = {}

    for item, _level in doc.iterate_items():
        if not item.prov:
            continue
        prov = item.prov[0]
        base = {"idx": len(elements), "page_no": prov.page_no, "bbox": _bbox(prov, doc)}

        if isinstance(item, PictureItem):
            n = fig_count.get(prov.page_no, 0) + 1
            fig_count[prov.page_no] = n
            image_path = None
            img = item.get_image(doc)
            if img is not None:
                fname = f"fig_p{prov.page_no:03d}_{n:02d}.png"
                img.save(fig_dir / fname)
                image_path = f"figures/{doc_id}/{fname}"
            elements.append({**base, "type": "figure",
                             "caption": item.caption_text(doc),
                             "image_path": image_path})

        elif isinstance(item, TableItem):
            elements.append({**base, "type": "table",
                             "caption": item.caption_text(doc),
                             "markdown": item.export_to_markdown(doc=doc)})

        elif isinstance(item, SectionHeaderItem):
            elements.append({**base, "type": "section_header",
                             "level": item.level, "text": item.text})

        else:
            text = getattr(item, "text", "") or ""
            if text.strip():
                elements.append({**base, "type": "text",
                                 "label": str(item.label.value), "text": text})

    return elements