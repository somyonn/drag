"""Tests for UI preset query runner."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.profiles.preset_query import get_preset_by_id, load_ui_presets, run_preset_query


class PresetConfigTest(unittest.TestCase):
    def test_load_six_presets(self) -> None:
        cfg = load_ui_presets()
        self.assertEqual(len(cfg["presets"]), 6)
        self.assertEqual(cfg["default_preset"], "balanced")

    def test_balanced_preset(self) -> None:
        cfg = load_ui_presets()
        p = get_preset_by_id(cfg, "balanced")
        self.assertEqual(p["label"], "균형")
        self.assertEqual(p["retrieval_k"], 14)
        self.assertEqual(p["top_k"], 7)
        self.assertEqual(p["rerank"], "mmr")
        self.assertEqual(p["privacy_mode"], "redaction")

    def test_privacy_accuracy_preset(self) -> None:
        cfg = load_ui_presets()
        p = get_preset_by_id(cfg, "privacy_accuracy")
        self.assertEqual(p["label"], "다중 개인정보 처리")
        self.assertEqual(p["retrieval_k"], 6)
        self.assertEqual(p["top_k"], 3)
        self.assertEqual(p["privacy_mode"], "vault")


class RunPresetQueryTest(unittest.TestCase):
    @patch("rag.profiles.preset_query.pick_llm")
    @patch("rag.profiles.preset_query.load_index_cached")
    @patch("rag.profiles.preset_query.retrieve_top_k")
    @patch("rag.profiles.preset_query._append_log")
    def test_low_latency_redaction(
        self,
        mock_log,
        mock_retrieve,
        mock_load_index,
        mock_pick_llm,
    ) -> None:
        from rag.core.schemas import RetrievedChunk

        mock_load_index.return_value = {
            "meta": {},
            "vectorizer": MagicMock(),
        }
        mock_retrieve.return_value = [
            RetrievedChunk(
                chunk_id="c1",
                doc_id="d1",
                source_uri="data/docs/a.txt",
                score=0.9,
                text="Docker compose example",
            )
        ]
        llm = MagicMock()
        llm.generate_with_timing.return_value = ("answer text", 12.0)
        mock_pick_llm.return_value = llm

        cfg = load_ui_presets()
        preset = get_preset_by_id(cfg, "low_latency")
        with patch("rag.profiles.preset_query.make_pseudonymizer") as mock_make:
            from rag.profiles.privacy.pseudonymizer import RedactionPseudonymizer

            mock_make.return_value = RedactionPseudonymizer()
            result = run_preset_query(
                "How do I use Docker?",
                preset,
                log_path=Path("/dev/null"),
            )
        self.assertEqual(result["preset"], "low_latency")
        self.assertEqual(result["privacy_mode"], "redaction")
        self.assertEqual(result["pseudonymization_mode"], "redaction")

    @patch("rag.profiles.preset_query.make_pseudonymizer")
    @patch("rag.profiles.preset_query.pick_llm")
    @patch("rag.profiles.preset_query.load_index_cached")
    @patch("rag.profiles.preset_query.retrieve_top_k")
    @patch("rag.profiles.preset_query._append_log")
    def test_balanced_redaction(
        self,
        mock_log,
        mock_retrieve,
        mock_load_index,
        mock_pick_llm,
        mock_make_pseudo,
    ) -> None:
        from rag.core.schemas import RetrievedChunk
        from rag.profiles.privacy.pseudonymizer import RedactionPseudonymizer

        mock_load_index.return_value = {
            "meta": {},
            "vectorizer": MagicMock(),
        }
        mock_retrieve.return_value = [
            RetrievedChunk(
                chunk_id="c1",
                doc_id="d1",
                source_uri="data/docs/a.txt",
                score=0.9,
                text="Docker compose example",
            )
        ]
        llm = MagicMock()
        llm.generate_with_timing.return_value = ("answer text", 12.0)
        mock_pick_llm.return_value = llm
        mock_make_pseudo.return_value = RedactionPseudonymizer()

        cfg = load_ui_presets()
        preset = get_preset_by_id(cfg, "balanced")
        result = run_preset_query(
            "How do I use Docker?",
            preset,
            log_path=Path("/dev/null"),
        )
        self.assertEqual(result["preset"], "balanced")
        self.assertEqual(result["privacy_mode"], "redaction")
        self.assertEqual(result["pseudonymization_mode"], "redaction")
        self.assertEqual(result["retrieval_k"], 14)
        self.assertEqual(result["top_k"], 7)


if __name__ == "__main__":
    unittest.main()
