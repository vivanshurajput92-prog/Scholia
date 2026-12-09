"""Parse one PDF with Docling: Markdown, cached JSON, figure crops and a figure manifest.

Usage (run from the project root, with the venv active):
    python parse_one.py data/pdfs/notes01.pdf
    python parse_one.py data/pdfs/notes01.pdf --pages 1 3     # quick test on pages 1-3
    python parse_one.py data/pdfs/notes01.pdf --force         # re-parse even if cached

Outputs:
    data/cache/<doc_id>.docling.json   full Docling document (reload instead of re-parsing)
    data/cache/<doc_id>.md             Markdown, with HTML entities unescaped
    data/cache/<doc_id>.figures.json   one record per figure: page, bbox, image path, caption guess
    data/figures/<doc_id>_p<page>_f<n>.png   figure crops for the vision LLM
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # silence the Windows symlink warning

import argparse
import html
import json
import pathlib
import time
from collections import Counter

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem

CACHE = pathlib.Path("data/cache")
FIGURES = pathlib.Path("data/figures")


def build_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False                 # digital PDFs already have a text layer
    opts.do_formula_enrichment = False   # very slow on CPU; formulas go to the vision LLM later
    opts.generate_picture_images = True  # required to get figure crops
    opts.images_scale = 2.0              # crop resolution (roughly 144 DPI)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def label_of(item) -> str:
    return getattr(item.label, "value", str(item.label))


def guess_caption(doc, items, idx, pic) -> str:
    """Docling's own caption if it found one, else the next text block on the same page."""
    try:
        cap = pic.caption_text(doc)
        if cap:
            return cap.strip()
    except Exception:
        pass
    page = pic.prov[0].page_no
    for item, _ in items[idx + 1: idx + 4]:
        if not item.prov or item.prov[0].page_no != page:
            break
        if label_of(item) in ("caption", "text") and getattr(item, "text", ""):
            return item.text.strip()
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", help="path to the PDF, e.g. data/pdfs/notes01.pdf")
    ap.add_argument("--pages", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="only parse this page range (for quick tests)")
    ap.add_argument("--force", action="store_true", help="re-parse even if a cache exists")
    args = ap.parse_args()

    pdf = pathlib.Path(args.pdf)
    if not pdf.exists():
        raise SystemExit(f"File not found: {pdf}")

    doc_id = pdf.stem
    if args.pages:                       # keep partial test runs separate from the real cache
        doc_id += f"_p{args.pages[0]}-{args.pages[1]}"

    CACHE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    json_path = CACHE / f"{doc_id}.docling.json"
    if json_path.exists() and not args.force:
        print(f"{json_path} already exists. Use --force to re-parse.")
        return

    # 1. Parse
    t = time.perf_counter()
    kwargs = {"page_range": tuple(args.pages)} if args.pages else {}
    result = build_converter().convert(str(pdf), **kwargs)
    doc = result.document
    print(f"Parsed in {time.perf_counter() - t:.1f}s")

    # 2. Save the cache and the Markdown
    doc.save_as_json(json_path)
    markdown = html.unescape(doc.export_to_markdown())
    (CACHE / f"{doc_id}.md").write_text(markdown, encoding="utf-8")

    # 3. Save figure crops and build the manifest
    items = list(doc.iterate_items())
    manifest = []
    n = 0
    for idx, (item, _) in enumerate(items):
        if not isinstance(item, PictureItem) or not item.prov:
            continue
        page = item.prov[0].page_no
        img = item.get_image(doc)        # PIL image, or None if crops were not generated
        path = None
        if img is not None:
            path = FIGURES / f"{doc_id}_p{page}_f{n}.png"
            img.save(path)
        b = item.prov[0].bbox
        manifest.append({
            "figure_id": f"{doc_id}_p{page}_f{n}",
            "doc_id": doc_id,
            "page": page,
            "bbox": [b.l, b.t, b.r, b.b],
            "image_path": str(path) if path else None,
            "caption_guess": guess_caption(doc, items, idx, item),
        })
        n += 1

    (CACHE / f"{doc_id}.figures.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Summary
    counts = Counter(label_of(i) for i, _ in items)
    pages = sorted({i.prov[0].page_no for i, _ in items if i.prov})
    if pages:
        print(f"Pages seen: {pages[0]} to {pages[-1]}")
    print("Elements:", dict(counts))
    saved = sum(1 for m in manifest if m["image_path"])
    print(f"Figures saved: {saved} of {len(manifest)} detected")
    for m in manifest:
        print(f"  page {m['page']:>3}  {m['image_path']}  caption guess: {m['caption_guess'][:60]!r}")


if __name__ == "__main__":
    main()