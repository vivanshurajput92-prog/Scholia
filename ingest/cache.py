#ingest/cache.py
import hashlib
import json
import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA_DIR / "cache"      # doc.json per document
PAGES_DIR = DATA_DIR / "pages"      # page images, one subfolder per document
FIGURES_DIR = DATA_DIR / "figures"  # figure crops, one subfolder per document


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hash the file bytes (not the filename) so renamed copies dedupe."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def doc_id_for(path: str | Path) -> str:
    return file_sha256(path)[:16]


def doc_dir(doc_id: str) -> Path:
    return CACHE_DIR / doc_id


def doc_json_path(doc_id: str) -> Path:
    return doc_dir(doc_id) / "doc.json"


def is_indexed(doc_id: str) -> bool:
    """A doc counts as parsed only if its final doc.json exists."""
    return doc_json_path(doc_id).exists()


def make_doc_dirs(doc_id: str) -> None:
    doc_dir(doc_id).mkdir(parents=True, exist_ok=True)
    (PAGES_DIR / doc_id).mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / doc_id).mkdir(parents=True, exist_ok=True)


def resolve(rel_path: str) -> Path:
    """Turn a stored path like 'pages/<doc_id>/p001.png' into a real path."""
    return DATA_DIR / rel_path


def write_json_atomic(path: str | Path, data: dict) -> None:
    """Write to a temp file, then rename, so a crash never leaves a half-written doc.json."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)