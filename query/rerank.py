#query/rerank.py
import math
import os
from typing import Literal

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch.nn as nn
from sentence_transformers import CrossEncoder

from query.hybrid import RetrievalMode, retrieve_hybrid

RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
RERANKER_MAX_LENGTH = 512

_reranker: CrossEncoder | None = None

def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        try:
            _reranker = CrossEncoder(
                RERANKER_MODEL_NAME,
                max_length=RERANKER_MAX_LENGTH,
                local_files_only=True,
            )
        except OSError:
            _reranker = CrossEncoder(
                RERANKER_MODEL_NAME,
                max_length=RERANKER_MAX_LENGTH,
            )
    return _reranker


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping raw logits into (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _format_rerank_passage(candidate: dict) -> str:
    """Build a compact passage string within the 512-token cross-encoder ceiling."""
    fname = candidate.get("filename") or ""
    sec = candidate.get("section_title") or "General"
    body = (candidate.get("text") or "").strip()
    return f"Document: {fname} | Section: {sec}\n{body}"


def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    batch_size: int = 16,
    min_score: float | None = None,
) -> list[dict]:
    """
    Score (query, candidate) pairs with BAAI/bge-reranker-base and return top_k.

    Adds `rerank_logit` (raw score), `rerank_score` (sigmoid in [0, 1]),
    and `rerank_rank` (1-indexed) to copied candidate dicts.
    """
    query = query.strip()
    if not query or not candidates:
        return []

    pairs = [(query, _format_rerank_passage(c)) for c in candidates]
    raw_logits = get_reranker().predict(
        pairs,
        batch_size=batch_size,
        activation_fn=nn.Identity(),
        show_progress_bar=False,
    )

    scored: list[dict] = []
    for cand, logit in zip(candidates, raw_logits):
        logit_f = float(logit)
        prob = _sigmoid(logit_f)
        if min_score is not None and prob < min_score:
            continue
        item = dict(cand)
        item["rerank_logit"] = logit_f
        item["rerank_score"] = prob
        scored.append(item)

    scored.sort(
        key=lambda x: (
            -x["rerank_logit"],
            -float(x.get("rrf_score", 0.0)),
            str(x.get("chunk_id", "")),
        )
    )

    top_hits = scored[:top_k]
    for rank, item in enumerate(top_hits, start=1):
        item["rerank_rank"] = rank
    return top_hits


def retrieve_and_rerank(
    query: str,
    top_k: int = 5,
    fetch_k: int = 20,
    rerank_pool: int = 20,
    mode: RetrievalMode = "hybrid",
    filename: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
    use_reranker: bool = True,
    min_score: float | None = None,
) -> list[dict]:
    """
    Full retrieval pipeline: Hybrid RRF (fetch_k per branch -> rerank_pool)
    followed by optional BGE cross-encoder reranking (-> top_k).
    """
    pool_k = max(rerank_pool, top_k) if use_reranker else top_k
    candidates = retrieve_hybrid(
        query=query,
        top_k=pool_k,
        fetch_k=fetch_k,
        mode=mode,
        filename=filename,
        chunk_types=chunk_types,
        include_references=include_references,
    )
    if not use_reranker:
        return candidates[:top_k]

    return rerank_candidates(
        query=query,
        candidates=candidates,
        top_k=top_k,
        min_score=min_score,
    )