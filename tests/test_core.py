from __future__ import annotations

import unittest

from vnm.gate import compute_features, decide, fit_thresholds
from vnm.prior import copied_contiguous, validate_prior
from vnm.retrieval import filter_and_refill, fusion_score


class CoreTests(unittest.TestCase):
    def test_fusion_score(self):
        self.assertAlmostEqual(fusion_score(0.8, 0.4, 0.9), 0.76)

    def test_leakage_filter_and_refill(self):
        query = {"image_id": "1", "src_en": "A red cat sits."}
        neighbors = [
            {"image_id": "1", "en_text": "different", "score": 1.0},
            {"image_id": "2", "en_text": "a red cat sits", "score": 0.9},
            {"image_id": "3", "en_text": "a dog runs", "score": 0.8},
            {"image_id": "4", "en_text": "a bird flies", "score": 0.7},
        ]
        kept, counts = filter_and_refill(query, neighbors, final_k=2)
        self.assertEqual(len(kept), 2)
        self.assertEqual(counts["same_image"], 1)
        self.assertEqual(counts["identical_caption"], 1)

    def test_copy_constraint(self):
        targets = ["foo bar baz", "other target phrase"]
        self.assertTrue(copied_contiguous("bar baz", targets))
        self.assertFalse(copied_contiguous("bar other", targets))
        prior = validate_prior({"src_keywords": ["bat"], "lexicon": {"bat": ["bar baz", "invented"]}}, targets)
        self.assertEqual(prior["lexicon"]["bat"], ["bar baz"])

    def test_gate(self):
        rows = [
            {"src_en": "a man holds a bat", "retrieved": [
                {"score": 0.9, "en_text": "a man swings a bat"},
                {"score": 0.8, "en_text": "a player holds a bat"},
                {"score": 0.7, "en_text": "a man with a bat"},
                {"score": 0.6, "en_text": "a baseball bat"},
            ]}
        ] * 4
        fitted = fit_thresholds(rows, k=4, tau=0.02, strictness=0.2)
        features = compute_features(rows[0], k=4, tau=0.02)
        on, reason, _ = decide(features, fitted["thresholds"])
        self.assertTrue(on)
        self.assertEqual(reason, "ok")


if __name__ == "__main__":
    unittest.main()
