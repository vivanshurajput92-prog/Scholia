#query/hybrid.py
from typing import Literal
from qdrant_client import models
from ingest.index import search_dense, search_sparse

RetrievalMode = Literal["hybrid", "dense", "sparse"]

def reciprocal_rank_fusion(
    dense_hits: list[models.ScoredPoint],
    sparse_hits: list[models.ScoredPoint],
    k: int = 60,
    w_dense: float = 1.0,
    w_sparse: float = 1.0,
    top_k: int = 20,
) -> list[dict]:
    """
    Fuse dense and sparse ranked lists using weighted Reciprocal Rank Fusion:
        RRF(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))

    Ranks are 1-indexed. Chunks appearing in both lists accumulate both terms;
    chunks appearing in only one list keep their single-branch contribution.
    """
    fused: dict[str, dict] = {}

    def _upsert_branch(
        hits: list[models.ScoredPoint],
        branch: Literal["dense", "sparse"],
        weight: float,
    ) -> None:
        if weight <= 0:
            return
        for rank, hit in enumerate(hits, start=1):
            cid = str(hit.id)
            if cid not in fused:
                payload = dict(hit.payload or {})
                fused[cid] = {
                    "chunk_id": cid,
                    **payload,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "dense_score": None,
                    "sparse_rank": None,
                    "sparse_score": None,
                    "matched_by": [],
                }

            entry = fused[cid]
            entry["rrf_score"] += weight / (k + rank)
            entry[f"{branch}_rank"] = rank
            entry[f"{branch}_score"] = float(hit.score)
            entry["matched_by"].append(branch)

    _upsert_branch(dense_hits, "dense", w_dense)
    _upsert_branch(sparse_hits, "sparse", w_sparse)

    def _sort_key(item: dict) -> tuple:
        best_rank = min(
            item["dense_rank"] if item["dense_rank"] is not None else 10**9,
            item["sparse_rank"] if item["sparse_rank"] is not None else 10**9,
        )
        dense_tie = item["dense_score"] if item["dense_score"] is not None else -1.0
        return (-item["rrf_score"], best_rank, -dense_tie, item["chunk_id"])

    ranked = sorted(fused.values(), key=_sort_key)
    for final_rank, item in enumerate(ranked[:top_k], start=1):
        item["rrf_rank"] = final_rank
    return ranked[:top_k]


def retrieve_hybrid(
    query: str,
    top_k: int = 20,
    fetch_k: int = 20,
    mode: RetrievalMode = "hybrid",
    filename: str | None = None,
    chunk_types: list[str] | None = None,
    include_references: bool = False,
    rrf_k: int = 60,
    w_dense: float = 1.0,
    w_sparse: float = 1.0,
) -> list[dict]:
    """
    Run dense, sparse, or hybrid RRF retrieval against Qdrant `text_chunks`.

    Returns up to `top_k` normalized candidate dicts sorted by RRF score,
    ready to pass directly into Task 2's cross-encoder reranker.
    """
    if mode not in ("hybrid", "dense", "sparse"):
        raise ValueError(f"Invalid mode={mode!r}; expected 'hybrid', 'dense', or 'sparse'.")

    query = query.strip()
    if not query:
        return []

    branch_k = max(fetch_k, top_k)

    dense_hits = (
        search_dense(
            query=query,
            top_k=branch_k,
            filename=filename,
            chunk_types=chunk_types,
            include_references=include_references,
        )
        if mode in ("hybrid", "dense")
        else []
    )

    sparse_hits = (
        search_sparse(
            query=query,
            top_k=branch_k,
            filename=filename,
            chunk_types=chunk_types,
            include_references=include_references,
        )
        if mode in ("hybrid", "sparse")
        else []
    )

    return reciprocal_rank_fusion(
        dense_hits=dense_hits,
        sparse_hits=sparse_hits,
        k=rrf_k,
        w_dense=w_dense,
        w_sparse=w_sparse,
        top_k=top_k,
    )