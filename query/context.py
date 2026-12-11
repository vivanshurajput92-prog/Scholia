# query/context.py
from ingest.chunk import estimate_tokens
DEFAULT_MAX_CONTEXT_TOKENS = 4200

def _format_page_range(page_no: int, page_end: int) -> str:
    return f"{page_no}" if page_no == page_end else f"{page_no}-{page_end}"


def assemble_context(
    reranked_hits: list[dict],
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    use_parent: bool = True,
) -> tuple[str, list[dict]]:
    """
    Convert top-K reranked child chunks into deduplicated, token-budgeted
    context blocks for LLM generation.

    Returns:
        (formatted_context_str, sources_metadata_list)
    """
    if not reranked_hits:
        return "", []

    merged_blocks: list[dict] = []

    for hit in reranked_hits:
        doc_id = hit.get("doc_id", "")
        filename = hit.get("filename", "unknown.pdf")
        section = hit.get("section_title") or "General"
        page_no = int(hit.get("page_no", 0))
        page_end = int(hit.get("page_end", page_no))
        chunk_type = hit.get("chunk_type", "text")
        chunk_id = str(hit.get("chunk_id", ""))
        rerank_score = float(hit.get("rerank_score", 0.0))
        rerank_logit = float(hit.get("rerank_logit", 0.0))

        body = (
            (hit.get("parent_text") if use_parent else hit.get("text"))
            or hit.get("text")
            or ""
        ).strip()
        if not body:
            continue

        # Deduplicate identical or fully contained parent windows within the same section
        duplicate_of: dict | None = None
        for existing in merged_blocks:
            if (
                existing["doc_id"] == doc_id
                and existing["section_title"] == section
                and existing["chunk_type"] == chunk_type
            ):
                if body == existing["text"] or body in existing["text"]:
                    duplicate_of = existing
                    break
                if existing["text"] in body:
                    existing["text"] = body
                    duplicate_of = existing
                    break

        if duplicate_of is not None:
            duplicate_of["page_no"] = min(duplicate_of["page_no"], page_no)
            duplicate_of["page_end"] = max(duplicate_of["page_end"], page_end)
            duplicate_of["rerank_score"] = max(duplicate_of["rerank_score"], rerank_score)
            duplicate_of["rerank_logit"] = max(duplicate_of["rerank_logit"], rerank_logit)
            if chunk_id and chunk_id not in duplicate_of["chunk_ids"]:
                duplicate_of["chunk_ids"].append(chunk_id)
            continue

        merged_blocks.append({
            "doc_id": doc_id,
            "filename": filename,
            "section_title": section,
            "page_no": page_no,
            "page_end": page_end,
            "chunk_type": chunk_type,
            "text": body,
            "rerank_score": rerank_score,
            "rerank_logit": rerank_logit,
            "image_path": hit.get("image_path"),
            "bbox": hit.get("bbox"),
            "chunk_ids": [chunk_id] if chunk_id else [],
        })

    # Pack blocks cleanly within max_context_tokens (always keep at least the #1 hit)
    formatted_parts: list[str] = []
    sources: list[dict] = []
    used_tokens = 0

    for block in merged_blocks:
        page_str = _format_page_range(block["page_no"], block["page_end"])
        ref_idx = len(sources) + 1
        header = (
            f"[{ref_idx}] Source: {block['filename']} | Page: {page_str} | "
            f"Section: {block['section_title']} | Type: {block['chunk_type']}"
        )
        block_str = f"{header}\n{block['text']}"
        block_toks = estimate_tokens(block_str)

        if sources and used_tokens + block_toks > max_context_tokens:
            break

        formatted_parts.append(block_str)
        used_tokens += block_toks

        sources.append({
            "ref_idx": ref_idx,
            "filename": block["filename"],
            "doc_id": block["doc_id"],
            "page_no": block["page_no"],
            "page_end": block["page_end"],
            "page_label": page_str,
            "section_title": block["section_title"],
            "chunk_type": block["chunk_type"],
            "rerank_score": round(block["rerank_score"], 4),
            "rerank_logit": round(block["rerank_logit"], 3),
            "image_path": block["image_path"],
            "bbox": block["bbox"],
            "chunk_ids": block["chunk_ids"],
            "snippet": block["text"][:240],
        })

    return "\n\n---\n\n".join(formatted_parts), sources