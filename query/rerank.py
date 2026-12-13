# query/rerank.py
import math
import os
import time
from typing import Literal

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import requests

from query.hybrid import RetrievalMode, retrieve_hybrid

# Local CPU fallback (lazy-loaded only if remote GPU reranker is disabled/unavailable)
RERANKER_MODEL_NAME = os.getenv("LOCAL_RERANKER_MODEL", "BAAI/bge-reranker-base")
RERANKER_MAX_LENGTH = 512

# Remote GPU reranker (shares Kaggle/Modal server with VISUAL_EMBED_URL by default)
REMOTE_RERANK_MAX_LENGTH = int(os.getenv("REMOTE_RERANK_MAX_LENGTH", "1536"))
REMOTE_RERANK_TIMEOUT = (10, 60)

_reranker = None
_session: requests.Session | None = None
_remote_disabled_reason: str | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
    return _session


def _get_remote_rerank_url() -> str | None:
    if os.getenv("USE_REMOTE_RERANKER", "true").strip().lower() not in ("1", "true", "yes"):
        return None
    base = (os.getenv("RERANK_URL") or os.getenv("VISUAL_EMBED_URL") or "").strip().rstrip("/")
    if not base:
        return None
    return base if base.endswith("/rerank") else f"{base}/rerank"


def get_reranker():
    """Lazy-load local BGE CrossEncoder only when needed as CPU fallback."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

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


def _prob_to_logit(p: float) -> float:
    p_clamped = min(max(p, 1e-7), 1.0 - 1e-7)
    return math.log(p_clamped / (1.0 - p_clamped))


def _format_rerank_passage(candidate: dict, include_meta: bool = True) -> str:
    """Format passage text with lightweight provenance metadata for the reranker."""
    fname = candidate.get("filename") or ""
    sec = candidate.get("section_title") or "General"
    body = (candidate.get("text") or "").strip()
    if not include_meta:
        return f"Document: {fname} | Section: {sec}\n{body}"

    pno = candidate.get("page_no")
    pend = candidate.get("page_end") or pno
    ctype = candidate.get("chunk_type") or "text"
    page_str = f"{pno}" if pno == pend else f"{pno}-{pend}"
    return f"Document: {fname} | Page: {page_str} | Type: {ctype} | Section: {sec}\n{body}"


def _predict_remote(
    query: str,
    passages: list[str],
    url: str,
    max_attempts: int = 3,
) -> tuple[list[float], list[float]] | None:
    """
    Call Kaggle/Modal POST /rerank returning (logits, probs).
    Returns None on permanent 404 (old server without /rerank) or repeated failure.
    """
    global _remote_disabled_reason
    payload = {
        "query": query,
        "passages": passages,
        "max_length": REMOTE_RERANK_MAX_LENGTH,
    }
    sess = _get_session()

    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.post(url, json=payload, timeout=REMOTE_RERANK_TIMEOUT)
            if resp.status_code == 404:
                _remote_disabled_reason = f"404 Not Found at {url}"
                print(f"[rerank] {_remote_disabled_reason} — falling back to local {RERANKER_MODEL_NAME}")
                return None
            resp.raise_for_status()
            data = resp.json()
            probs = [float(s) for s in data["scores"]]
            if "logits" in data and len(data["logits"]) == len(probs):
                logits = [float(x) for x in data["logits"]]
            else:
                logits = [_prob_to_logit(p) for p in probs]
            return logits, probs
        except Exception as exc:
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
            else:
                print(
                    f"[rerank] Remote reranker failed ({type(exc).__name__}: {exc}) "
                    f"— falling back to local {RERANKER_MODEL_NAME}"
                )
    return None


def _predict_local(
    query: str,
    passages: list[str],
    batch_size: int = 16,
) -> tuple[list[float], list[float]]:
    import torch.nn as nn

    pairs = [(query, p) for p in passages]
    raw_logits = get_reranker().predict(
        pairs,
        batch_size=batch_size,
        activation_fn=nn.Identity(),
        show_progress_bar=False,
    )
    logits = [float(x) for x in raw_logits]
    probs = [_sigmoid(x) for x in logits]
    return logits, probs


def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    batch_size: int = 16,
    min_score: float | None = None,
) -> list[dict]:
    """
    Score (query, candidate) pairs using remote GPU Qwen3-Reranker (via RERANK_URL
    or VISUAL_EMBED_URL) with automatic fallback to local BAAI/bge-reranker-base.

    Adds `rerank_logit` (raw yes-no logit), `rerank_score` (calibrated prob in [0, 1]),
    `rerank_backend`, and `rerank_rank` (1-indexed) to copied candidate dicts.
    """
    query = query.strip()
    if not query or not candidates:
        return []

    remote_url = None if _remote_disabled_reason else _get_remote_rerank_url()
    logits: list[float] | None = None
    probs: list[float] | None = None
    backend = "local_bge"

    if remote_url:
        remote_passages = [_format_rerank_passage(c, include_meta=True) for c in candidates]
        remote_out = _predict_remote(query, remote_passages, url=remote_url)
        if remote_out is not None:
            logits, probs = remote_out
            backend = "remote_gpu"

    if logits is None or probs is None:
        local_passages = [_format_rerank_passage(c, include_meta=False) for c in candidates]
        logits, probs = _predict_local(query, local_passages, batch_size=batch_size)

    scored: list[dict] = []
    for cand, logit_f, prob in zip(candidates, logits, probs):
        if min_score is not None and prob < min_score:
            continue
        item = dict(cand)
        item["rerank_logit"] = logit_f
        item["rerank_score"] = prob
        item["rerank_backend"] = backend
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
    followed by optional GPU/local reranking (-> top_k).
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