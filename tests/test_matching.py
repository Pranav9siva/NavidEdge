"""Unit tests for blocking, similarity features, rule baseline, and pairwise evaluator."""

from __future__ import annotations

import unittest

from src.matching.baseline import rule_score_pair
from src.matching.blocking import generate_candidate_pairs
from src.matching.evaluate import compute_pairwise_metrics
from src.matching.features import compute_pair_features
from src.matching.normalize import normalize_record


class TestMatchingRulesAndEval(unittest.TestCase):
    def test_same_person_with_nickname_and_swapped_dob_scores_high(self) -> None:
        r1 = normalize_record({
            "record_id": "R1",
            "source_system": "ehr_hospital",
            "first_name": "William",
            "last_name": "Anderson",
            "dob": "1985-04-09",
            "gender": "M",
            "phone": "(555) 222-3344",
            "address_line": "100 Oak Street",
        })
        r2 = normalize_record({
            "record_id": "R2",
            "source_system": "clinic_portal",
            "first_name": "Bill",
            "last_name": "Anderson",
            "dob": "04/09/1985",  # DD/MM/YYYY swapped day/month
            "gender": "M",
            "phone": "555-222-3344",
            "address_line": "100 Oak St",
        })
        pairs, _ = generate_candidate_pairs([r1, r2])
        self.assertEqual(pairs, [(0, 1)])
        feats = compute_pair_features(r1, r2)
        self.assertEqual(feats["nickname_match"], 1.0)
        self.assertEqual(feats["dob_swapped_dm"], 1.0)
        self.assertGreaterEqual(rule_score_pair(feats), 0.72)

    def test_pairwise_metrics_math(self) -> None:
        truth = {"R1": "E1", "R2": "E1", "R3": "E1", "R4": "E2"}
        pred = {"R1": "P1", "R2": "P1", "R3": "P2", "R4": "P3"}
        # True pairs: (R1,R2), (R1,R3), (R2,R3) = 3
        # Pred pairs: (R1,R2) = 1 -> TP=1, FP=0, FN=2 -> P=1.0, R=1/3, F1=0.5
        m = compute_pairwise_metrics(pred, truth)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["fn"], 2)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.3333, places=3)
        self.assertAlmostEqual(m["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
