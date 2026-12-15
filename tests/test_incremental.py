"""Unit tests for Phase 5 kickoff migration, 5th source, and incremental linking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
import numpy as np

from src.db.database import apply_kickoff_migration, apply_schema, create_blocking_indexes, db_session
from src.db.loader import fetch_blocking_candidates, insert_records, upsert_entities_and_links
from src.matching.features import FEATURE_NAMES, compute_pair_features
from src.matching.grouping import link_incremental_record
from src.matching.normalize import normalize_record


def _dummy_trained_bundle() -> dict:
    # Train tiny deterministic model on synthetic clean match vs mismatch pairs
    m1 = normalize_record({
        "record_id": "T1", "source_system": "ehr_hospital",
        "first_name": "Sarah", "last_name": "Connor", "dob": "1984-05-12",
        "gender": "F", "phone": "5551112222", "address_line": "10 Main St",
        "email": "sarah.connor@example.org",
    })
    m2 = normalize_record({
        "record_id": "T2", "source_system": "telehealth_v5",
        "first_name": "Sarah", "last_name": "Connor", "dob": "1984/05/12",
        "gender": "F", "phone": "555-111-2222", "email": "sarah.connor@example.org",
    })
    n1 = normalize_record({
        "record_id": "N1", "source_system": "ehr_hospital",
        "first_name": "James", "last_name": "Bond", "dob": "1970-01-01",
        "gender": "M", "phone": "5559990000", "address_line": "99 Elm Rd",
    })
    pos = [compute_pair_features(m1, m2) for _ in range(30)]
    neg = [compute_pair_features(m1, n1) for _ in range(30)]
    X = np.array([[fd[k] for k in FEATURE_NAMES] for fd in (pos + neg)], dtype=np.float32)
    y = np.array([1] * 30 + [0] * 30, dtype=np.int32)
    clf = HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=5, random_state=42)
    clf.fit(X, y)
    return {
        "model": clf,
        "model_version": "test-v1",
        "threshold": 0.65,
        "review_low": 0.40,
    }


class TestIncrementalLinking(unittest.TestCase):
    def test_kickoff_migration_and_incremental_attach(self) -> None:
        bundle = _dummy_trained_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with db_session(db_path) as conn:
                apply_schema(conn)
                apply_kickoff_migration(conn)
                create_blocking_indexes(conn)

                anchor = {
                    "record_id": "ANC_1",
                    "source_system": "ehr_hospital",
                    "first_name": "Sarah",
                    "last_name": "Connor",
                    "dob": "1984-05-12",
                    "gender": "F",
                    "phone": "(555) 111-2222",
                    "address_line": "10 Main Street",
                    "email": "sarah.connor@example.org",
                }
                insert_records(conn, [anchor], split_name="train")
                upsert_entities_and_links(
                    conn,
                    [("ENT_ANCHOR_1", "sarah", "connor", "1984-05-12")],
                    [("ANC_1", "ENT_ANCHOR_1", 1.0, "test-v1", "seed")],
                )

                late_telehealth = normalize_record({
                    "record_id": "LATE_1",
                    "source_system": "telehealth_v5",
                    "first_name": "Sarah",
                    "last_name": "Connor",
                    "dob": "1984/05/12",
                    "gender": "F",
                    "phone": "555-111-2222",
                    "email": "sarah.connor@example.org",
                })
                cands = fetch_blocking_candidates(conn, late_telehealth, limit=20)
                self.assertEqual(len(cands), 1)
                outcome = link_incremental_record(late_telehealth, cands, bundle)
                self.assertEqual(outcome["decision"], "attach_existing")
                self.assertEqual(outcome["matched_entity_id"], "ENT_ANCHOR_1")


if __name__ == "__main__":
    unittest.main()
