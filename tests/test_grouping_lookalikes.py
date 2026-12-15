"""Targeted unit tests for twin/family lookalike separation and transitive conflict resolution."""

from __future__ import annotations

import unittest

from src.matching.features import compute_pair_features
from src.matching.grouping import cluster_records, connected_components_naive
from src.matching.normalize import normalize_record


class TestLookalikesAndConflictResolution(unittest.TestCase):
    def test_twins_same_dob_address_surname_kept_separate(self) -> None:
        twin_a = normalize_record({
            "record_id": "TWIN_1",
            "source_system": "ehr_hospital",
            "first_name": "Jacob",
            "middle_name": "Allen",
            "last_name": "Miller",
            "dob": "1998-06-15",
            "gender": "M",
            "phone": "(555) 777-8899",
            "address_line": "42 Maple Avenue",
            "member_id": "MEM-11112222",
        })
        twin_b = normalize_record({
            "record_id": "TWIN_2",
            "source_system": "pharmacy_rx",
            "first_name": "Ethan",
            "middle_name": "Scott",
            "last_name": "Miller",
            "dob": "15-Jun-1998",
            "gender": "M",
            "phone": "555-777-8899",
            "address_line": "42 Maple Ave",
            "member_id": "****3333",
        })
        feats = compute_pair_features(twin_a, twin_b)
        self.assertEqual(feats["twin_risk_flag"], 1.0)

        # Even if a noisy score were high, conflict-aware clustering must NOT merge them
        pred, review = cluster_records(
            [twin_a, twin_b],
            [(0, 1, 0.85, feats)],
            match_threshold=0.70,
            review_low=0.45,
        )
        self.assertNotEqual(pred["TWIN_1"], pred["TWIN_2"])
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["reason"], "possible_twin_conflict")

    def test_family_household_lookalike_kept_separate(self) -> None:
        parent = normalize_record({
            "record_id": "FAM_1",
            "source_system": "ehr_hospital",
            "first_name": "Robert",
            "last_name": "Garcia",
            "dob": "1965-03-20",
            "phone": "5553334444",
            "address_line": "88 Pine Road",
        })
        child = normalize_record({
            "record_id": "FAM_2",
            "source_system": "clinic_portal",
            "first_name": "Lucas",
            "last_name": "Garcia",
            "dob": "20/03/1994",
            "phone": "555-333-4444",
            "address_line": "88 Pine Rd",
        })
        feats = compute_pair_features(parent, child)
        self.assertEqual(feats["family_risk_flag"], 1.0)

        pred, _ = cluster_records([parent, child], [(0, 1, 0.78, feats)], match_threshold=0.70)
        self.assertNotEqual(pred["FAM_1"], pred["FAM_2"])

    def test_transitive_conflict_resolved_unlike_naive_cc(self) -> None:
        # A ~ B (0.90), B ~ C (0.80), but A and C have distinct full member IDs (conflict!)
        a = normalize_record({
            "record_id": "REC_A",
            "source_system": "ehr_hospital",
            "first_name": "Alex",
            "last_name": "Lee",
            "dob": "1990-01-10",
            "member_id": "MEM-10000001",
        })
        b = normalize_record({
            "record_id": "REC_B",
            "source_system": "clinic_portal",
            "first_name": "Alex",
            "last_name": "Lee",
            "dob": "10/01/1990",
            "member_id": "",
        })
        c = normalize_record({
            "record_id": "REC_C",
            "source_system": "ehr_hospital",
            "first_name": "Alex",
            "last_name": "Lee",
            "dob": "1990-01-10",
            "member_id": "MEM-99999999",
        })
        f_ab = compute_pair_features(a, b)
        f_bc = compute_pair_features(b, c)
        f_ac = compute_pair_features(a, c)

        scored = [(0, 1, 0.90, f_ab), (1, 2, 0.80, f_bc), (0, 2, 0.10, f_ac)]
        naive = connected_components_naive([a, b, c], scored, match_threshold=0.70)
        self.assertEqual(naive["REC_A"], naive["REC_C"])  # Naive CC chains falsely!

        pred, review = cluster_records([a, b, c], scored, match_threshold=0.70)
        self.assertEqual(pred["REC_A"], pred["REC_B"])
        self.assertNotEqual(pred["REC_A"], pred["REC_C"])
        self.assertTrue(any(r["reason"] == "transitive_conflict_blocked" for r in review))


if __name__ == "__main__":
    unittest.main()
