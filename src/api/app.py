"""Flask application exposing health, version, OpenAPI docs, matching, ingest, and review queue."""

from __future__ import annotations

import logging
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request

from src.config import settings
from src.db.database import apply_kickoff_migration, apply_schema, create_blocking_indexes, db_session
from src.db.loader import (
    fetch_blocking_candidates,
    fuzzy_search_by_name,
    insert_records,
    save_review_queue_items,
    upsert_entities_and_links,
)
from src.matching.baseline import rule_score_pair
from src.matching.classifier import load_model_bundle
from src.matching.features import compute_pair_features
from src.matching.grouping import _has_hard_conflict, link_incremental_record
from src.matching.normalize import normalize_record

logger = logging.getLogger("patient_matching.api")

ALLOWED_SOURCES = {
    "ehr_hospital",
    "claims_payer",
    "pharmacy_rx",
    "clinic_portal",
    "telehealth_v5",
}


def _resolve_git_sha() -> str:
    env_sha = os.getenv("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _validate_record_payload(payload: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    src = str(payload.get("source_system") or "").strip().lower()
    if src not in ALLOWED_SOURCES:
        return None, f"Invalid or missing 'source_system'. Must be one of: {sorted(ALLOWED_SOURCES)}"

    has_identity = any(
        str(payload.get(k) or "").strip()
        for k in ("first_name", "last_name", "raw_name", "phone", "member_id", "email")
    )
    if not has_identity:
        return None, "At least one identifying field (name, phone, member_id, or email) is required."

    cleaned = dict(payload)
    cleaned["source_system"] = src
    if not str(cleaned.get("record_id") or "").strip():
        cleaned["record_id"] = f"API_{uuid.uuid4().hex[:12].upper()}"
    return cleaned, None


def _build_openapi_spec() -> dict[str, Any]:
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "Track E — Patient Record Matching API",
            "version": settings.model_version,
            "description": "Entity resolution API for multi-source patient records, incremental linking, and human review queue.",
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Health check",
                    "responses": {"200": {"description": "Service and database health status"}},
                }
            },
            "/version": {
                "get": {
                    "summary": "Build commit SHA and model version",
                    "responses": {"200": {"description": "Version metadata"}},
                }
            },
            "/match": {
                "post": {
                    "summary": "Score a patient record against existing indexed entities",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {
                        "200": {"description": "Ranked match candidates and decision"},
                        "400": {"description": "Validation error"},
                    },
                }
            },
            "/ingest": {
                "post": {
                    "summary": "Incrementally ingest and link one or more late-batch records",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {
                        "200": {"description": "Incremental linking summary"},
                        "400": {"description": "Validation error"},
                    },
                }
            },
            "/review-queue": {
                "get": {
                    "summary": "List uncertain candidate pairs awaiting review",
                    "parameters": [
                        {"name": "status", "in": "query", "schema": {"type": "string", "default": "pending"}},
                        {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 50}},
                    ],
                    "responses": {"200": {"description": "Review queue items with reasons"}},
                }
            },
            "/search": {
                "get": {
                    "summary": "Fuzzy patient name lookup (pg_trgm GIN on Postgres, normalized LIKE on SQLite)",
                    "parameters": [
                        {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}},
                        {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 20}},
                    ],
                    "responses": {
                        "200": {"description": "Matching source records"},
                        "400": {"description": "Missing query parameter"},
                    },
                }
            },
        },
    }


def create_app(
    db_path: Path | str | None = None,
    model_path: Path | str | None = None,
    db_backend: str | None = None,
    database_url: str | None = None,
) -> Flask:
    """Application factory for testing and production serving."""
    app = Flask(__name__)
    resolved_db = Path(db_path) if db_path is not None else settings.sqlite_path
    resolved_backend = (
        db_backend
        if db_backend is not None
        else ("sqlite" if db_path is not None else settings.db_backend)
    )
    resolved_dsn = database_url if database_url is not None else settings.database_url
    resolved_model = Path(model_path) if model_path is not None else settings.model_path

    def open_db():
        return db_session(resolved_db, backend=resolved_backend, database_url=resolved_dsn)

    # Ensure schema & kickoff columns exist on startup
    with open_db() as conn:
        apply_schema(conn)
        apply_kickoff_migration(conn)
        create_blocking_indexes(conn)

    app.config["DB_PATH"] = resolved_db
    app.config["DB_BACKEND"] = resolved_backend
    app.config["MODEL_PATH"] = resolved_model
    app.config["GIT_SHA"] = _resolve_git_sha()
    app.config["_MODEL_BUNDLE"] = None

    def get_model_bundle() -> dict[str, Any] | None:
        bundle = app.config.get("_MODEL_BUNDLE")
        if bundle is None and resolved_model.exists():
            bundle = load_model_bundle(resolved_model)
            app.config["_MODEL_BUNDLE"] = bundle
        return bundle

    @app.get("/health")
    def health() -> tuple[Response, int]:
        with open_db() as conn:
            rec_count = list(conn.execute("SELECT COUNT(*) AS c FROM source_record").fetchone())[0]
            ent_count = list(conn.execute("SELECT COUNT(*) AS c FROM entity").fetchone())[0]
            rev_count = list(
                conn.execute("SELECT COUNT(*) AS c FROM review_queue WHERE status = ?", ("pending",)).fetchone()
            )[0]
        return jsonify({
            "status": "ok",
            "db_backend": resolved_backend,
            "counts": {
                "source_record": rec_count,
                "entity": ent_count,
                "pending_review": rev_count,
            },
        }), 200

    @app.get("/version")
    def version() -> tuple[Response, int]:
        bundle = get_model_bundle()
        return jsonify({
            "commit_sha": app.config["GIT_SHA"],
            "model_version": bundle["model_version"] if bundle else f"{settings.model_version}-rule-fallback",
            "threshold": bundle["threshold"] if bundle else settings.match_threshold,
            "model_loaded": bundle is not None,
        }), 200

    @app.get("/openapi.json")
    def openapi_json() -> tuple[Response, int]:
        return jsonify(_build_openapi_spec()), 200

    @app.get("/docs")
    def docs_ui() -> tuple[Response, int]:
        html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Patient Record Matching API Docs</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    code, pre { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
    .endpoint { border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; margin: 1rem 0; }
    .method { font-weight: 700; color: #047857; margin-right: 0.5rem; }
  </style>
</head>
<body>
  <h1>Track E — Patient Record Matching API</h1>
  <p>OpenAPI 3.0 JSON schema: <a href="/openapi.json">/openapi.json</a></p>
  <div class="endpoint"><span class="method">GET</span><code>/health</code> — Database status and table counts</div>
  <div class="endpoint"><span class="method">GET</span><code>/version</code> — Git commit SHA and active model version</div>
  <div class="endpoint"><span class="method">POST</span><code>/match</code> — Find likely matching patient records and entity IDs</div>
  <div class="endpoint"><span class="method">POST</span><code>/ingest</code> — Incrementally ingest and link late-batch records</div>
  <div class="endpoint"><span class="method">GET</span><code>/review-queue</code> — List uncertain candidate pairs with reasons</div>
  <div class="endpoint"><span class="method">GET</span><code>/search?q=name</code> — Fuzzy name lookup across normalized patient records</div>
</body>
</html>"""
        return Response(html, mimetype="text/html"), 200

    @app.post("/match")
    def match_record() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        record, err = _validate_record_payload(payload)
        if err or record is None:
            return jsonify({"error": err}), 400

        norm_rec = normalize_record(record)
        bundle = get_model_bundle()

        with open_db() as conn:
            candidates = fetch_blocking_candidates(conn, norm_rec, limit=100)

        if bundle is not None:
            outcome = link_incremental_record(norm_rec, candidates, bundle)
            scoring_mode = bundle["model_version"]
        else:
            # Rule-based fallback when no trained joblib exists yet
            matches: list[dict[str, Any]] = []
            review_items: list[dict[str, Any]] = []
            best_eid = None
            best_score = 0.0
            for row in candidates:
                cand_norm = {
                    "record_id": row["record_id"],
                    "first_norm": row["first_norm"],
                    "first_canonical": row["first_canonical"],
                    "middle_initial": row["middle_initial"],
                    "last_norm": row["last_norm"],
                    "last_soundex": row["last_soundex"],
                    "first_soundex": "",
                    "dob_iso": row["dob_iso"],
                    "gender_norm": row["gender_norm"],
                    "phone_norm": row["phone_norm"],
                    "address_norm": row["address_norm"],
                    "postal_norm": row["postal_norm"],
                    "member_full": row["member_full"],
                    "member_last4": row["member_last4"],
                    "email_norm": row.get("email_norm", ""),
                }
                feats = compute_pair_features(norm_rec, cand_norm)
                sc = rule_score_pair(feats)
                conflict = _has_hard_conflict(feats)
                eid = row.get("linked_entity_id")
                if conflict is None and sc >= settings.match_threshold:
                    matches.append({"record_id": row["record_id"], "entity_id": eid, "score": sc})
                    if eid and sc > best_score:
                        best_score = sc
                        best_eid = eid
                elif sc >= settings.review_low_threshold:
                    review_items.append({
                        "candidate_record_id": row["record_id"],
                        "entity_id": eid,
                        "score": sc,
                        "reason": conflict or f"uncertain_score_{sc:.2f}",
                    })
            matches.sort(key=lambda m: m["score"], reverse=True)
            outcome = {
                "decision": "attach_existing" if best_eid else "new_entity",
                "matched_entity_id": best_eid,
                "best_score": best_score,
                "matches": matches,
                "review_items": review_items,
            }
            scoring_mode = "rule_baseline_fallback"

        logger.info(
            "match_decision record_id=%s source=%s candidates=%d decision=%s entity=%s score=%.4f",
            norm_rec["record_id"],
            norm_rec["source_system"],
            len(candidates),
            outcome["decision"],
            outcome["matched_entity_id"],
            outcome["best_score"],
        )

        return jsonify({
            "query_record_id": norm_rec["record_id"],
            "normalized": norm_rec,
            "candidates_evaluated": len(candidates),
            "scoring_mode": scoring_mode,
            **outcome,
        }), 200

    @app.post("/ingest")
    def ingest_records() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        raw_list = payload.get("records") if "records" in payload else [payload]
        if not isinstance(raw_list, list) or not raw_list:
            return jsonify({"error": "'records' must be a non-empty list of record objects."}), 400

        validated: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_list):
            rec, err = _validate_record_payload(item)
            if err or rec is None:
                return jsonify({"error": f"Record at index {idx}: {err}"}), 400
            validated.append(rec)

        bundle = get_model_bundle()
        if bundle is None:
            return jsonify({"error": "Trained model artifact not found; run pipeline before /ingest."}), 503

        results: list[dict[str, Any]] = []
        with open_db() as conn:
            for rec in validated:
                norm_rec = normalize_record(rec)
                candidates = fetch_blocking_candidates(conn, norm_rec, limit=100)
                outcome = link_incremental_record(norm_rec, candidates, bundle)

                insert_records(conn, [rec], split_name="incremental")
                if outcome["matched_entity_id"]:
                    entity_id = outcome["matched_entity_id"]
                    entities_to_upsert = []
                    links_to_upsert = [(
                        rec["record_id"],
                        entity_id,
                        float(outcome["best_score"]),
                        bundle["model_version"],
                        "incremental_attach",
                    )]
                else:
                    entity_id = f"ENT_INC_{uuid.uuid4().hex[:8].upper()}"
                    entities_to_upsert = [(
                        entity_id,
                        norm_rec["first_canonical"],
                        norm_rec["last_norm"],
                        norm_rec["dob_iso"],
                    )]
                    links_to_upsert = [(
                        rec["record_id"],
                        entity_id,
                        1.0,
                        bundle["model_version"],
                        "incremental_new_entity",
                    )]

                upsert_entities_and_links(conn, entities_to_upsert, links_to_upsert)

                if outcome["review_items"]:
                    rq_tuples = [
                        (rec["record_id"], item["candidate_record_id"], item["score"], item["reason"])
                        for item in outcome["review_items"]
                        if item["candidate_record_id"] != rec["record_id"]
                    ]
                    if rq_tuples:
                        save_review_queue_items(conn, rq_tuples)

                logger.info(
                    "incremental_ingest record_id=%s source=%s decision=%s entity_id=%s score=%.4f",
                    rec["record_id"],
                    rec["source_system"],
                    outcome["decision"],
                    entity_id,
                    outcome["best_score"],
                )
                results.append({
                    "record_id": rec["record_id"],
                    "decision": outcome["decision"],
                    "entity_id": entity_id,
                    "best_score": outcome["best_score"],
                    "review_flagged": len(outcome["review_items"]),
                })

        return jsonify({"ingested_count": len(results), "results": results}), 200

    @app.get("/review-queue")
    def list_review_queue() -> tuple[Response, int]:
        status = str(request.args.get("status", "pending")).strip().lower()
        if status not in ("pending", "merged", "rejected"):
            return jsonify({"error": "Invalid status. Must be 'pending', 'merged', or 'rejected'."}), 400
        try:
            limit = max(1, min(500, int(request.args.get("limit", 50))))
        except ValueError:
            return jsonify({"error": "'limit' must be an integer."}), 400

        with open_db() as conn:
            rows = conn.execute(
                """
                SELECT
                    rq.review_id, rq.record_id_1, rq.record_id_2, rq.score, rq.reason, rq.status, rq.created_at,
                    s1.source_system AS src_1, s1.first_name AS first_1, s1.last_name AS last_1, s1.dob_iso AS dob_1, s1.address_norm AS addr_1,
                    s2.source_system AS src_2, s2.first_name AS first_2, s2.last_name AS last_2, s2.dob_iso AS dob_2, s2.address_norm AS addr_2
                FROM review_queue rq
                JOIN source_record s1 ON s1.record_id = rq.record_id_1
                JOIN source_record s2 ON s2.record_id = rq.record_id_2
                WHERE rq.status = ?
                ORDER BY rq.score DESC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()

        return jsonify({
            "status": status,
            "count": len(rows),
            "items": [dict(r) for r in rows],
        }), 200

    @app.post("/review-queue/<int:review_id>/resolve")
    def resolve_review_item(review_id: int) -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        action = str(payload.get("action") or "").strip().lower()
        if action not in ("merged", "rejected"):
            return jsonify({"error": "Invalid 'action'. Must be 'merged' or 'rejected'."}), 400

        with open_db() as conn:
            cur = conn.execute(
                "UPDATE review_queue SET status = ? WHERE review_id = ?",
                (action, review_id),
            )
            if cur.rowcount == 0:
                return jsonify({"error": f"Review item {review_id} not found."}), 404
        return jsonify({"review_id": review_id, "status": action}), 200

    @app.get("/search")
    def search_records() -> tuple[Response, int]:
        q = str(request.args.get("q") or "").strip()
        if not q:
            return jsonify({"error": "Query parameter 'q' is required."}), 400
        try:
            limit = max(1, min(100, int(request.args.get("limit", 20))))
        except ValueError:
            return jsonify({"error": "'limit' must be an integer."}), 400
        with open_db() as conn:
            hits = fuzzy_search_by_name(conn, q, limit=limit)
        return jsonify({"query": q, "count": len(hits), "results": hits}), 200

    return app


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    flask_app = create_app()
    flask_app.run(host="0.0.0.0", port=settings.port)
