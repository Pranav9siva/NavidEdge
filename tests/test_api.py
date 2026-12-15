"""API smoke, validation, match, ingest, and review-queue tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.api.app import create_app
from src.matching.classifier import save_model_bundle
from tests.test_incremental import _dummy_trained_bundle


class TestAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp_dir.name)
        self.db_path = tmp_path / "api_test.db"
        self.model_path = tmp_path / "model.joblib"
        save_model_bundle(_dummy_trained_bundle(), self.model_path)
        self.app = create_app(db_path=self.db_path, model_path=self.model_path)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_health_version_and_docs(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["status"], "ok")

        r_ver = self.client.get("/version")
        self.assertEqual(r_ver.status_code, 200)
        self.assertTrue(r_ver.get_json()["model_loaded"])

        r_spec = self.client.get("/openapi.json")
        self.assertEqual(r_spec.status_code, 200)
        self.assertIn("/match", r_spec.get_json()["paths"])

        r_docs = self.client.get("/docs")
        self.assertEqual(r_docs.status_code, 200)

    def test_validation_rejects_bad_payload(self) -> None:
        r_bad_src = self.client.post("/match", json={"source_system": "unknown_src", "first_name": "A"})
        self.assertEqual(r_bad_src.status_code, 400)

        r_no_id = self.client.post("/match", json={"source_system": "ehr_hospital"})
        self.assertEqual(r_no_id.status_code, 400)

    def test_ingest_then_match_and_review_queue(self) -> None:
        r_ing1 = self.client.post("/ingest", json={
            "record_id": "API_REC_1",
            "source_system": "ehr_hospital",
            "first_name": "Sarah",
            "last_name": "Connor",
            "dob": "1984-05-12",
            "gender": "F",
            "phone": "(555) 111-2222",
            "email": "sarah.connor@example.org",
        })
        self.assertEqual(r_ing1.status_code, 200)
        ent_id = r_ing1.get_json()["results"][0]["entity_id"]

        # Subsequent /match from 5th source telehealth_v5 should link to same entity
        r_match = self.client.post("/match", json={
            "source_system": "telehealth_v5",
            "first_name": "Sarah",
            "last_name": "Connor",
            "dob": "1984/05/12",
            "gender": "F",
            "phone": "555-111-2222",
            "email": "sarah.connor@example.org",
        })
        self.assertEqual(r_match.status_code, 200)
        body = r_match.get_json()
        self.assertEqual(body["decision"], "attach_existing")
        self.assertEqual(body["matched_entity_id"], ent_id)

        r_rq = self.client.get("/review-queue?status=pending")
        self.assertEqual(r_rq.status_code, 200)
        self.assertIn("items", r_rq.get_json())

        r_search = self.client.get("/search?q=Sarah+Connor")
        self.assertEqual(r_search.status_code, 200)
        self.assertGreaterEqual(r_search.get_json()["count"], 1)


if __name__ == "__main__":
    unittest.main()
