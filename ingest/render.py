#ingest/render.py
from pathlib import Path
import pymupdf
from ingest.cache import PAGES_DIR

DPI = 150


def render_pages(pdf_path: str | Path, doc_id: str, dpi: int = DPI) -> list[dict]:
    """Render every page to data/pages/<doc_id>/pNNN.png. Returns 1-based page records."""
    out_dir = PAGES_DIR / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            page_no = i + 1                                   # PyMuPDF is 0-based; we use 1-based
            filename = f"p{page_no:03d}.png"
            pix = page.get_pixmap(dpi=dpi)
            pix.save(str(out_dir / filename))
            pages.append({
                "page_no": page_no,
                "image_path": f"pages/{doc_id}/{filename}",   # relative to the data/ folder
                "width": pix.width,
                "height": pix.height,
            })
    return pages