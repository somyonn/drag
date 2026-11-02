"""Tests for vault and FPE pseudonymization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.profiles.privacy.factory import make_pseudonymizer
from rag.profiles.privacy.fpe_engine import fpe_decrypt_token, fpe_encrypt_span
from rag.profiles.privacy.detect import PiiSpan, detect_spans


class VaultPseudonymizerTest(unittest.TestCase):
    def test_phone_round_trip(self) -> None:
        p = make_pseudonymizer("vault", session_key="s1")
        original = "call 010-1234-5678 now"
        tokenized, counts = p.tokenize_text(original)
        self.assertNotIn("010-1234-5678", tokenized)
        self.assertEqual(counts.get("phone"), 1)
        restored, stats = p.detokenize_text(tokenized)
        self.assertIn("010-1234-5678", restored)
        self.assertEqual(stats.success_rate, 1.0)

    def test_consistent_surrogate_in_session(self) -> None:
        p = make_pseudonymizer("vault", session_key="s2")
        a, _ = p.tokenize_text("010-1234-5678")
        b, _ = p.tokenize_text("phone 010-1234-5678 again")
        self.assertEqual(a.count("010-"), 0)
        self.assertEqual(a.count(b.split()[1]), 1)

    def test_in_answer_success_rate_ignores_unused_session_tokens(self) -> None:
        p = make_pseudonymizer("vault", session_key="s4")
        tokenized_query, _ = p.tokenize_text("query 010-1111-2222")
        p.tokenize_text("context 010-3333-4444")
        answer_text = tokenized_query.replace("query ", "call back ")
        restored, stats = p.detokenize_text(answer_text)
        self.assertIn("010-1111-2222", restored)
        self.assertEqual(stats.tokens_in_answer, 1)
        self.assertEqual(stats.success_rate, 1.0)
        self.assertGreater(stats.session_tokens, 1)
        self.assertLess(stats.session_success_rate, 1.0)


class FpePseudonymizerTest(unittest.TestCase):
    def test_ff1_phone_round_trip(self) -> None:
        span = PiiSpan("phone", 0, 13, "010-1234-5678")
        enc = fpe_encrypt_span(span)
        self.assertNotEqual(enc, span.text)
        dec = fpe_decrypt_token(enc, "phone")
        self.assertEqual(dec, span.text)

    def test_fpe_mode_tokenize_detokenize(self) -> None:
        p = make_pseudonymizer("fpe", session_key="s3")
        text = "user 010-1234-5678 and john@example.com"
        tokenized, counts = p.tokenize_text(text)
        self.assertNotIn("010-1234-5678", tokenized)
        self.assertNotIn("john@example.com", tokenized)
        self.assertGreaterEqual(counts.get("phone", 0), 1)
        self.assertGreaterEqual(counts.get("email", 0), 1)
        restored, stats = p.detokenize_text(tokenized)
        self.assertIn("010-1234-5678", restored)
        self.assertIn("john@example.com", restored)
        self.assertEqual(stats.success_rate, 1.0)


class DetectSpansTest(unittest.TestCase):
    def test_non_overlapping(self) -> None:
        spans = detect_spans("mail a@b.com phone 010-1234-5678")
        self.assertGreaterEqual(len(spans), 2)
        for i in range(len(spans) - 1):
            self.assertLessEqual(spans[i].end, spans[i + 1].start)


if __name__ == "__main__":
    unittest.main()
