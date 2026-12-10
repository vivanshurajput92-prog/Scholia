from collections import Counter
from ingest.parse import extract_elements, parse_to_docling
from ingest.cache import doc_id_for, make_doc_dirs, resolve
from ingest.render import render_pages

pdf = "data/pdfs/notes02.pdf"
doc_id = doc_id_for(pdf)
make_doc_dirs(doc_id)

pages = render_pages(pdf, doc_id)
print(len(pages), pages[0])
print(resolve(pages[0]["image_path"]).exists())   # expect True


doc = parse_to_docling(pdf, doc_id)
elements = extract_elements(doc, doc_id)

print("pages:", len(doc.pages), "| elements:", len(elements))
print(Counter(e["type"] for e in elements))

for e in elements[:25]:
    preview = (e.get("text") or e.get("caption") or e.get("markdown") or "")[:70].replace("\n", " ")
    print(f'p{e["page_no"]:>2} | {e["type"]:<14} | {preview}')