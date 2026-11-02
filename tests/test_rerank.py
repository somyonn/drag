"""Unit tests for rag.profiles.rerank."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.feature_extraction.text import TfidfVectorizer

from rag.core.schemas import RetrievedChunk
from rag.profiles.rerank import (
    apply_rerank,
    rerank_dedup_doc,
    rerank_mmr,
    resolve_retrieval_params,
)


def _chunk(chunk_id: str, doc_id: str, score: float, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_uri=f"/docs/{doc_id}.txt",
        score=score,
        text=text,
    )


class RerankNoneScoreTest(unittest.TestCase):
    def test_none_truncates(self) -> None:
        chunks = [_chunk("a", "d1", 0.9, "a"), _chunk("b", "d2", 0.8, "b"), _chunk("c", "d3", 0.7, "c")]
        out = apply_rerank(chunks, mode="none", top_k=2)
        self.assertEqual([c.chunk_id for c in out], ["a", "b"])

    def test_score_matches_relevance_order(self) -> None:
        chunks = [_chunk("a", "d1", 0.9, "a"), _chunk("b", "d2", 0.5, "b")]
        out = apply_rerank(chunks, mode="score", top_k=2)
        self.assertEqual(out[0].chunk_id, "a")


class DedupDocTest(unittest.TestCase):
    def test_one_chunk_per_doc_first(self) -> None:
        chunks = [
            _chunk("c1", "docA", 0.95, "a1"),
            _chunk("c2", "docA", 0.90, "a2"),
            _chunk("c3", "docB", 0.85, "b1"),
        ]
        out = rerank_dedup_doc(chunks, top_k=2)
        self.assertEqual([c.chunk_id for c in out], ["c1", "c3"])

    def test_backfill_when_few_unique_docs(self) -> None:
        chunks = [
            _chunk("c1", "docA", 0.95, "a1"),
            _chunk("c2", "docA", 0.90, "a2"),
        ]
        out = rerank_dedup_doc(chunks, top_k=2)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].chunk_id, "c1")
        self.assertEqual(out[1].chunk_id, "c2")


class MmrTest(unittest.TestCase):
    def setUp(self) -> None:
        texts = [
            "docker compose build multi stage",
            "docker compose build multi stage pipeline",
            "aws ec2 instance types",
        ]
        self.vectorizer = TfidfVectorizer()
        self.vectorizer.fit(texts)
        self.chunks = [
            _chunk("c1", "d1", 0.9, texts[0]),
            _chunk("c2", "d1", 0.88, texts[1]),
            _chunk("c3", "d2", 0.5, texts[2]),
        ]

    def test_mmr_promotes_diverse_chunk(self) -> None:
        query = "docker compose build"
        out = rerank_mmr(self.chunks, query, self.vectorizer, top_k=2, lambda_=0.5)
        ids = [c.chunk_id for c in out]
        self.assertEqual(len(out), 2)
        self.assertIn("c3", ids)

    def test_mmr_fallback_without_vectorizer(self) -> None:
        out = apply_rerank(self.chunks, mode="mmr", top_k=2, query="docker")
        self.assertEqual(len(out), 2)


class ResolveParamsTest(unittest.TestCase):
    def test_low_latency_single_k_no_rerank(self) -> None:
        rk, tk, mode, _ = resolve_retrieval_params(
            "low_latency",
            {"retrieval_k": 3},
            top_k=7,
            retrieval_k=14,
        )
        self.assertEqual(rk, 7)
        self.assertEqual(tk, 7)
        self.assertEqual(mode, "none")

    def test_privacy_uses_config_rerank(self) -> None:
        rk, tk, mode, _ = resolve_retrieval_params(
            "privacy",
            {"retrieval_k": 5, "top_k": 3, "rerank": "dedup_doc"},
        )
        self.assertEqual(rk, 5)
        self.assertEqual(tk, 3)
        self.assertEqual(mode, "dedup_doc")


if __name__ == "__main__":
    unittest.main()
