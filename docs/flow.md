# Track E — End-to-End Project Flow

This document explains the step-by-step execution flows for offline training/evaluation, sealed testing, Phase 5 kickoff changes, and live API matching & incremental ingest.

---

## 1. Offline Batch & Evaluation Flow (`python -m scripts.run_pipeline`)

```mermaid
flowchart LR
    A["1. Generate Data<br/>generate_dataset()<br/>199,998 records"] --> B["2. Sealed Split<br/>split_dataset()<br/>train / dev / sealed_test"]
    B --> C["3. Load DB & Benchmark<br/>load_csv_split()<br/>benchmark_indexes()"]
    C --> D["4. Baseline on Dev<br/>generate_candidate_pairs()<br/>score_pairs_baseline()"]
    D --> E["5. Train GBDT & Tune<br/>train_pairwise_classifier()<br/>cluster_records() on dev"]
    E --> F["6. Kickoff Phase 5<br/>apply_kickoff_migration()<br/>telehealth_v5 + incremental"]
    F --> G["7. Sealed Eval (ONCE)<br/>run_sealed_evaluation()<br/>sealed_test_predictions.csv"]
```

### Step-by-Step Breakdown
1. **Data Generation (`src/data/generator.py`)**:
   - Builds 85,000 synthetic entities (`DATA_SEED=42`), including ~4% twins and ~4% family lookalikes.
   - Renders 1–4 noisy records per entity across 4 sources into `data/records.csv`, an early 5,000-row sample into `data/sample_5k.csv`, and eval-only labels into `data/ground_truth.csv`.
2. **Entity-Disjoint Sealing (`src/data/split.py`)**:
   - Assigns each `entity_id` deterministically via `sha256(f"{SPLIT_SEED}:{entity_id}") % 100` (`SPLIT_SEED=20261215`, committed before modeling):
     - `train`: 140,340 records (59,548 entities)
     - `dev`: 20,208 records (8,571 entities)
     - `sealed_test`: 39,450 records (16,881 entities)
3. **Database Load & Index Verification (`src/db/`)**:
   - Creates `source_record`, `entity`, `record_entity_link`, and `review_queue` tables and loads all 199,998 records.
   - Runs `EXPLAIN QUERY PLAN` before and after creating B-tree blocking indexes (`artifacts/index_benchmark.json`).
4. **Blocking & Level 1 Rule Baseline (`src/matching/blocking.py`, `baseline.py`)**:
   - Blocks `dev` records across 6 keys (`sdx_byear`, `fsdx_byear`, `dob_finit`, `phone`, `mem4_byear`, `email`), reducing 204.2M possible pairs to 85,121 candidates (99.84% blocking recall).
   - Evaluates deterministic weighted scoring (`F1=0.9980`, `FP=6`).
5. **Level 2 Classifier & Conflict-Aware Clustering (`classifier.py`, `grouping.py`)**:
   - Extracts 24 pairwise features (`features.py`) and trains `HistGradientBoostingClassifier` on `train`.
   - Sweeps decision thresholds `0.50`–`0.85` on `dev` (`threshold=0.50`, `review_low=0.35`).
   - Runs conflict-aware clustering (`cluster_records`) to block transitive chains (`A~B, B~C, A not~C`) and twin/family lookalike merges (`F1=0.9981`, `P=1.0000`, `FP=0` vs. `FP=12` for naive connected components).
   - Persists `dev` entity links + 54 `review_queue` pairs to SQLite and saves error breakdown to `artifacts/dev_error_analysis.json`.
6. **Kickoff Phase 5 Changes**:
   - Applies non-destructive schema migration (`apply_kickoff_migration`) adding `email`, `email_norm`, and partial `idx_sr_email_norm`.
   - Evaluates 5th source (`telehealth_v5`, `F1=1.0000`), verifies incremental attachment on 50 late-batch records (`50/50` attached), and re-benchmarks all 5 index plans (`Q1`–`Q5`) on 200,048 rows.
7. **Single-Run Sealed Evaluation (`scripts/run_sealed_eval.py`)**:
   - Evaluates the frozen model **once** on `sealed_test_records.csv` (`P=0.9999`, `R=0.9955`, `F1=0.9977`, `FP=2`, `FN=155`) and writes `predictions/sealed_test_predictions.csv`.

---

## 2. Live API & Incremental Linking Flow (`src/api/app.py`)

```mermaid
sequenceDiagram
    participant Client
    participant API as Flask API (app.py)
    participant Norm as normalize_record()
    participant DB as SQLite / PostgreSQL
    participant ML as GBDT + link_incremental_record()

    Client->>API: POST /match or POST /ingest (JSON record)
    API->>API: _validate_record_payload() (source_system + identifier check)
    API->>Norm: Normalize names, DOB, phone, address, member_id, email
    Norm-->>API: Normalized fields + blocking keys
    API->>DB: fetch_blocking_candidates() (indexed parameterized SQL)
    DB-->>API: Candidate records + linked entity_ids
    API->>ML: Score pairs + run _has_hard_conflict()
    ML-->>API: decision ("attach_existing" or "new_entity") + review_items
    alt POST /ingest
        API->>DB: Insert source_record + upsert entity & record_entity_link
        API->>DB: Insert borderline/lookalike pairs into review_queue
    end
    API-->>Client: JSON response (entity_id, best_score, matches, review_items)
```

### Live Endpoint Behavior
- **`POST /match`**: Read-only scoring against indexed DB candidates; returns ranked matches, `matched_entity_id`, and any conflict/uncertainty flags without mutating DB state.
- **`POST /ingest`**: Accepts one record or `{"records": [...]}` batch, inserts into `source_record`, attaches to the best non-conflicting existing `entity_id` (or creates `ENT_INC_*`), writes `record_entity_link`, and queues uncertain/lookalike pairs in `review_queue`.
- **`GET /review-queue` & `POST /review-queue/<id>/resolve`**: Allows reviewers to inspect flagged pairs with reasons (`possible_twin_conflict`, `family_household_lookalike`, `transitive_conflict_blocked`, etc.) and resolve them as `merged` or `rejected`.
