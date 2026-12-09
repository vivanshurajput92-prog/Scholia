import importlib, sys

mods = ["pymupdf", "docling", "qdrant_client", "fastembed", "sentence_transformers",
        "llama_index.core", "langchain", "dotenv", "tqdm", "rapidfuzz", "torch"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, "->", e)

if len(sys.argv) > 1:                       # optional: python check_env.py data/pdfs/x.pdf
    import pymupdf
    doc = pymupdf.open(sys.argv[1])
    doc[0].get_pixmap(dpi=150).save("data/pages/test_p1.png")
    print(len(doc), "pages; saved data/pages/test_p1.png")