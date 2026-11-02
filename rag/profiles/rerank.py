"""Lightweight rerank strategies for retrieve-then-rerank RAG pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.indexing.embed import embed_query
from rag.core.schemas import RetrievedChunk

RERANK_MODES = ("none", "score", "mmr", "dedup_doc")
DEFAULT_MMR_LAMBDA = 0.7


def _normalize(vec: np.ndarray) -> np.ndarray:
    return vec / (np.linalg.norm(vec) + 1e-12)


def rerank_by_score(chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


def rerank_dedup_doc(chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Prefer at most one chunk per doc_id (highest score), then backfill."""
    if not chunks or top_k <= 0:
        return []

    by_score = sorted(chunks, key=lambda c: c.score, reverse=True)
    selected: list[RetrievedChunk] = []
    seen_docs: set[str] = set()

    for chunk in by_score:
        if chunk.doc_id in seen_docs:
            continue
        seen_docs.add(chunk.doc_id)
        selected.append(chunk)
        if len(selected) >= top_k:
            return selected

    selected_ids = {c.chunk_id for c in selected}
    for chunk in by_score:
        if chunk.chunk_id in selected_ids:
            continue
        selected.append(chunk)
        if len(selected) >= top_k:
            break
    return selected


def rerank_mmr(
    chunks: list[RetrievedChunk],
    query: str,
    vectorizer: TfidfVectorizer,
    top_k: int,
    *,
    lambda_: float = DEFAULT_MMR_LAMBDA,
) -> list[RetrievedChunk]:
    """Maximal Marginal Relevance using TF-IDF cosine similarity."""
    if not chunks or top_k <= 0:
        return []
    if len(chunks) <= top_k:
        return list(chunks)

    q_vec = _normalize(embed_query(vectorizer, query))
    chunk_vecs = [_normalize(embed_query(vectorizer, c.text)) for c in chunks]
    relevance = np.array([float(np.dot(q_vec, v)) for v in chunk_vecs])

    remaining = list(range(len(chunks)))
    selected: list[int] = []

    while remaining and len(selected) < top_k:
        best_idx: int | None = None
        best_score = -1e18
        for idx in remaining:
            rel = relevance[idx]
            if not selected:
                mmr = rel
            else:
                max_sim = max(float(np.dot(chunk_vecs[idx], chunk_vecs[s])) for s in selected)
                mmr = lambda_ * rel - (1.0 - lambda_) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_idx = idx
        assert best_idx is not None
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [chunks[i] for i in selected]


def apply_rerank(
    chunks: list[RetrievedChunk],
    *,
    mode: str,
    top_k: int,
    query: str | None = None,
    vectorizer: TfidfVectorizer | None = None,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
) -> list[RetrievedChunk]:
    mode = (mode or "none").lower()
    if mode not in RERANK_MODES:
        mode = "none"

    if mode == "none":
        return chunks[:top_k]
    if mode == "score":
        return rerank_by_score(chunks, top_k)
    if mode == "dedup_doc":
        return rerank_dedup_doc(chunks, top_k)
    if mode == "mmr":
        if not query or vectorizer is None:
            return rerank_by_score(chunks, top_k)
        return rerank_mmr(chunks, query, vectorizer, top_k, lambda_=mmr_lambda)
    return chunks[:top_k]


def resolve_retrieval_params(
    profile_name: str,
    profile: dict[str, Any],
    *,
    top_k: int | None = None,
    retrieval_k: int | None = None,
) -> tuple[int, int, str, float]:
    """Return (retrieval_k, top_k, rerank_mode, mmr_lambda) for a policy profile."""
    mmr_lambda = float(profile.get("mmr_lambda", DEFAULT_MMR_LAMBDA))
    rerank_mode = str(profile.get("rerank", "none")).lower()

    if profile_name == "low_latency":
        default_k = int(profile.get("retrieval_k", profile.get("top_k", 3)))
        if top_k is None and retrieval_k is None:
            k = default_k
        else:
            k = int(top_k if top_k is not None else (retrieval_k if retrieval_k is not None else default_k))
        return k, k, "none", mmr_lambda

    tk = int(top_k if top_k is not None else profile.get("top_k", 3))
    rk = int(retrieval_k if retrieval_k is not None else profile.get("retrieval_k", tk))
    if rk < tk:
        rk = tk
    if rerank_mode not in RERANK_MODES:
        rerank_mode = "none"
    return rk, tk, rerank_mode, mmr_lambda
