# ask.py
"""
Scholia — Interactive Dual-Branch Multimodal RAG CLI.

Usage:
  py ask.py                                  # interactive Q&A loop
  py ask.py "What is one gain length l_g?"   # single question
  py ask.py --doc notes01.pdf                # start filtered to one PDF
  py ask.py --text-only                      # disable visual branch & VLM
"""

import argparse
import json
import warnings

from dotenv import load_dotenv

load_dotenv(".env", override=True)
warnings.filterwarnings(
    "ignore", message="The model 'Qdrant/colmodernvbert' has been updated"
)

from ingest.cache import CACHE_DIR
from query.answer import answer_query


def list_indexed_docs() -> list[str]:
    names: list[str] = []
    if CACHE_DIR.exists():
        for doc_json in sorted(CACHE_DIR.glob("*/doc.json")):
            try:
                with open(doc_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("filename"):
                    names.append(data["filename"])
            except (OSError, json.JSONDecodeError):
                continue
    return sorted(set(names))


def print_result(res: dict) -> None:
    lat = res["latency_ms"]
    status = "ABSTAINED" if res["abstained"] else f"CONFIDENCE: {res['confidence'].upper()}"

    print(f"\n{'-' * 64}")
    print(f"Answer [{status}]:")
    print(res["answer"])

    cits = res.get("citations") or []
    if cits:
        print("\nCitations:")
        for c in cits:
            sec = f" | {c['section_title']}" if c.get("section_title") else ""
            ctype = c.get("chunk_type", "text")
            print(f"  - {c['filename']} (p. {c['page_label']}, {ctype}{sec})")
    elif not res["abstained"]:
        print("\nCitations: (none)")

    attached = res.get("attached_pages") or []
    if attached:
        print(f"Visual pages inspected: {', '.join(attached)}")

    print(
        f"Latency: total={lat['total']:.0f}ms "
        f"(hybrid+vis={lat['hybrid']:.0f}ms, visual={lat['visual']:.0f}ms, "
        f"rerank={lat['rerank']:.0f}ms, llm={lat['llm']:.0f}ms)"
    )
    print(f"{'-' * 64}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scholia Interactive RAG CLI")
    parser.add_argument("question", nargs="?", default=None, help="Optional single question to run.")
    parser.add_argument("--doc", type=str, default=None, help="Filter to a specific PDF filename.")
    parser.add_argument("--text-only", action="store_true", help="Run text-only RAG without visual branch.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of text chunks after reranking.")
    args = parser.parse_args()

    active_doc: str | None = args.doc
    use_multimodal: bool = not args.text_only

    # One-shot mode
    if args.question:
        res = answer_query(
            query=args.question,
            filename=active_doc,
            top_k=args.top_k,
            use_multimodal=use_multimodal,
        )
        print_result(res)
        return

    # Interactive mode
    docs = list_indexed_docs()
    print("=" * 64)
    print("Scholia RAG — Interactive Terminal")
    print(f"Indexed PDFs ({len(docs)}): {', '.join(docs) if docs else '(none yet — run py run_ingest.py)'}")
    print("Commands: /docs | /doc <filename|all> | /mm | /text | exit")
    print("=" * 64)

    while True:
        scope_tag = active_doc or "all docs"
        mode_tag = "multimodal" if use_multimodal else "text-only"
        try:
            q = input(f"\n[{mode_tag} | {scope_tag}] Ask your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Scholia.")
            break

        if not q:
            continue
        if q.lower() in {"exit", "quit", "/exit", "/quit"}:
            print("Exiting Scholia.")
            break
        if q.lower() == "/docs":
            docs = list_indexed_docs()
            print("Indexed PDFs:", ", ".join(docs) if docs else "(none)")
            continue
        if q.lower() == "/mm":
            use_multimodal = True
            print("Switched to multimodal mode (Hybrid Text + ColModernVBERT + VLM).")
            continue
        if q.lower() == "/text":
            use_multimodal = False
            print("Switched to text-only mode.")
            continue
        if q.lower().startswith("/doc"):
            parts = q.split(maxsplit=1)
            if len(parts) == 1 or parts[1].strip().lower() in {"all", "none", "*"}:
                active_doc = None
                print("Document filter cleared (searching all PDFs).")
            else:
                active_doc = parts[1].strip()
                print(f"Document filter set to: {active_doc}")
            continue

        res = answer_query(
            query=q,
            filename=active_doc,
            top_k=args.top_k,
            use_multimodal=use_multimodal,
        )
        print_result(res)


if __name__ == "__main__":
    main()