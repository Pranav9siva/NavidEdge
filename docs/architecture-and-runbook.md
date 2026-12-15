# Architecture & Operations Runbook

## 1. System Architecture

```
Raw Records (5 Sources)
   │
   ▼
[normalize.py]  ──►  Deterministic canonical names, Soundex, ISO DOB, phone, address, member_id, email
   │
   ├──► Batch Pipeline (scripts/run_pipeline.py)
   │       ├── generate_dataset() & split_dataset() -> train / dev / sealed_test
   │       ├── Multi-pass blocking (blocking.py) -> reduction ratio > 0.9995
   │       ├── Feature extraction (features.py) -> 24 similarity + twin/family flags
   │       ├── HistGradientBoostingClassifier (classifier.py) -> pairwise match probability
   │       └── Conflict-aware clustering (grouping.py) -> entities + review_queue
   │
   └──► Serving Layer (src/api/app.py + src/db/)
           ├── Parameterized SQLite (local) / PostgreSQL (docker-compose)
           ├── POST /match   -> indexed blocking + live scoring
           ├── POST /ingest  -> incremental entity attachment or new entity creation
           ├── GET  /search  -> fuzzy name lookup (pg_trgm on Postgres, LIKE on SQLite)
           ├── GET  /review-queue & POST /review-queue/<id>/resolve
           └── GET  /health, /version, /openapi.json, /docs
```

## 2. Setup & Runbook

### Local One-Command Setup & Pipeline Execution
```bash
python -m scripts.run_pipeline
```
This runs data generation (~200k records), entity-disjoint split, DB loading, before/after index `EXPLAIN QUERY PLAN` benchmarks, baseline & GBDT training, dev evaluation, error analysis, kickoff 5th-source + incremental checks, and single-run sealed test predictions (`predictions/sealed_test_predictions.csv`).

### Run Test Suite
```bash
python -m unittest discover -s tests -v
```

### Start API Server Locally
```bash
python -m src.api.app
# Endpoints available at http://localhost:8000/docs, /health, /version, /match, /ingest, /review-queue
```

### Docker Compose (PostgreSQL + pg_trgm + API)
```bash
docker compose up --build
```

## 3. API Reference

- **`GET /health`**: Returns `{"status": "ok", "counts": {"source_record", "entity", "pending_review"}}`.
- **`GET /version`**: Returns `commit_sha`, `model_version`, `threshold`, and `model_loaded`.
- **`GET /openapi.json`** & **`GET /docs`**: OpenAPI 3.0 spec and interactive endpoint reference.
- **`POST /match`**: Validates payload (`source_system` + at least one identifier), runs indexed DB blocking, returns `decision` (`attach_existing` | `new_entity`), `matched_entity_id`, ranked `matches`, and `review_items`.
- **`POST /ingest`**: Accepts a record or `{"records": [...]}` batch, inserts into `source_record`, attaches to best non-conflicting entity or creates `ENT_INC_*`, and persists uncertain pairs to `review_queue`.
- **`GET /search?q=<name>&limit=20`**: Normalized fuzzy name lookup (`pg_trgm` GIN index on PostgreSQL, normalized `LIKE` on SQLite).
- **`GET /review-queue?status=pending&limit=50`**: Lists uncertain/lookalike candidate pairs with scores and reasons.
- **`POST /review-queue/<review_id>/resolve`**: Marks a review item `merged` or `rejected`.

## 4. Troubleshooting

- **Model artifact missing (`503` on `/ingest`)**: Run `python -m scripts.run_pipeline` to generate `artifacts/pairwise_matcher.joblib` and populate `data/patient_matching.db`.
- **`400` validation errors on `/match` or `/ingest`**: Verify `source_system` is one of `ehr_hospital`, `claims_payer`, `pharmacy_rx`, `clinic_portal`, `telehealth_v5` and at least one identifying field is non-empty.
- **SQL Parameterization Audit**: All SQL statements use `?` placeholders; CI checks `.py` files under `src/` to reject any f-string SQL execution.
