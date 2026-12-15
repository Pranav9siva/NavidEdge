# MedResolve- A clinical matching focus

End-to-end multi-source patient entity resolution system with deterministic normalization, indexed blocking, pairwise GBDT classification, conflict-aware clustering (preventing twin/family false merges), human review queue, incremental late-batch linking, and a Flask REST API.

## Quick Start (One Command)

Run the full pipeline (200k-record generation with source-formatted `record_date`, entity-disjoint sealed split, SQLite DB load, before/after index `EXPLAIN QUERY PLAN` benchmark, Level 1 baseline & Level 2 GBDT training, dev error analysis, Phase 5 kickoff 5th source + incremental test, and single-run sealed test predictions):

```bash
python -m scripts.run_pipeline
```

Run the unit & API test suite:

```bash
python -m unittest discover -s tests -v
```

Start the API server:

```bash
python -m src.api.app
# Visit http://localhost:8000/docs or http://localhost:8000/health
```

Docker Compose (PostgreSQL + `pg_trgm` + API):

```bash
docker compose up --build
```

## Approach & Architecture

1. **Multi-Source Normalization ([`src/matching/normalize.py`](src/matching/normalize.py))**:
   - Standardizes 4 initial sources (`ehr_hospital`, `claims_payer`, `pharmacy_rx`, `clinic_portal`) plus the Phase 5 kickoff 5th source (`telehealth_v5` with `email`), handling source-specific DOB and `record_date` formats, `"LAST, FIRST"` parsing, 32 nickname clusters, Soundex phonetic codes, street abbreviations, and partial member IDs.
2. **Multi-Pass Blocking ([`src/matching/blocking.py`](src/matching/blocking.py))**:
   - Six blocking passes (`(last_soundex, birth_year)`, `(dob, first_initial)`, `phone`, `(member_last4, birth_year)`, `(first_soundex, birth_year)`, `email`) eliminate >99.95% of quadratic pairs while capturing **99.84%** of true `dev` pairs and **99.85%** of true `sealed_test` pairs.
3. **Pairwise Features & Classifier ([`src/matching/features.py`](src/matching/features.py), [`src/matching/classifier.py`](src/matching/classifier.py))**:
   - 24 pairwise similarity and conflict features (Jaro-Winkler, nickname match, swapped-name similarity, swapped day/month DOB detection, twin & family lookalike risk flags) feeding a `HistGradientBoostingClassifier`.
4. **Conflict-Aware Grouping & Review Queue ([`src/matching/grouping.py`](src/matching/grouping.py))**:
   - Resolves `A~B, B~C, A not~C` conflicts via greedy score-descending clustering with hard twin/family/member-ID conflict blocking, routing borderline and lookalike cases to `review_queue` with explicit reasons.
   - Supports `link_incremental_record()` for late-batch records via indexed DB blocking.

## Results Summary

### Matching Metrics (`dev` = 20,208 records | `sealed_test` = 39,450 records)

| Stage / Method | Split | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| Level 1 Rule Baseline | `dev` | 0.9997 | 0.9964 | 0.9980 | 6 | 64 |
| Level 2 GBDT + Naive Connected Components | `dev` | 0.9993 | 0.9988 | 0.9990 | 12 | 22 |
| **Level 2 GBDT + Conflict-Aware Clustering** | `dev` | **1.0000** | **0.9962** | **0.9981** | **0** | 67 |
| **Level 2 GBDT + Conflict-Aware Clustering** | `sealed_test` | **0.9999** | **0.9955** | **0.9977** | **2** | 155 |
| Kickoff 5th Source (`telehealth_v5`) | `kickoff` | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

- Incremental late-batch attach accuracy: **50 / 50**
- Sealed test predictions written once to [`predictions/sealed_test_predictions.csv`](predictions/sealed_test_predictions.csv).

### Storage Rationale, Schema & Index Plans (200,048 rows in `source_record`)

- **Why Relational (SQLite / PostgreSQL)**: Blocking lookups are equality queries on normalized keys (`(last_soundex, birth_year)`, `(dob_iso, first_initial)`, `phone_norm`, `member_last4`, `email_norm`), while `PRIMARY KEY (record_id)` on `record_entity_link` enforces 1-to-1 record-to-entity integrity. SQLite provides zero-setup local reproducibility; PostgreSQL 16 + `pg_trgm` ([`docker-compose.yml`](docker-compose.yml), [`sql/001_schema.sql`](sql/001_schema.sql)) is supported via `DB_BACKEND=postgres`.
- **Partitioning Trade-Off**: List partitioning by `source_system` ([`sql/004_partitioning.sql`](sql/004_partitioning.sql)) speeds single-source loads, but cross-source matching must scan/probe all 5 partitions (`Append`), so operational tables keep global B-tree indexes.

| Query | Before (`SCAN`) | After (`SEARCH ... USING INDEX`) | Speedup |
|---|---|---|---|
| `Q1_soundex_birth_year` | 176.265 ms | 0.400 ms (`idx_sr_soundex_byear`) | **440.7x** |
| `Q2_dob_first_initial` | 177.245 ms | 0.075 ms (`idx_sr_dob_first_init`) | **2,363.3x** |
| `Q3_phone_lookup` | 187.311 ms | 0.096 ms (`idx_sr_phone`) | **1,951.2x** |
| `Q4_member_last4_lookup` | 201.677 ms | 0.164 ms (`idx_sr_member_last4`) | **1,229.7x** |
| `Q5_email_lookup` | 180.962 ms | 0.064 ms (`idx_sr_email_norm`) | **2,827.5x** |

## Known Limitations

1. **Compound Blocking Drops**: Records that simultaneously drop `phone` and `member_id` while combining a nickname with a first-name typo can miss Soundex + first-initial blocking (`28` of `17,666` true `dev` pairs missed at blocking).
2. **Precision-Over-Recall Trade-Off**: Strict conflict guards keep false patient merges near zero (`FP=0` on `dev`, `FP=2` on `sealed_test`) at the cost of `~0.38%` recall on borderline multi-corruption cases (routed to `review_queue` instead of auto-merged).
3. **Synthetic Vocabulary & Email Signal**: Curated name/city lists and `{first}.{last}{yy}@example.org` emails simplify real-world surname skew, shared household emails, and correlated block missingness (documented in [`docs/DATA.md`](docs/DATA.md)).
4. **PostgreSQL Container Driver**: `psycopg[binary]` is kept optional in [`requirements.txt`](requirements.txt) for zero-dependency local Windows/SQLite runs; enable `psycopg[binary]` when running against PostgreSQL in Docker.

## Documentation & Module Map

- Architecture & module ownership: [`docs/architecture.md`](docs/architecture.md)
- End-to-end batch & live API flow: [`docs/flow.md`](docs/flow.md)
- Data specification & source formats: [`docs/data-spec.md`](docs/data-spec.md)
- Dataset generation, gaps, & sealed split: [`docs/DATA.md`](docs/DATA.md)
- Schema, constraints, index plans, & partitioning: [`docs/data-model.md`](docs/data-model.md)
- Metrics & error analysis: [`docs/evaluation-and-error-analysis.md`](docs/evaluation-and-error-analysis.md)
- Operations runbook & API reference: [`docs/architecture-and-runbook.md`](docs/architecture-and-runbook.md)
- AI error log: [`AI_USAGE.md`](AI_USAGE.md)
- Track ownership mapping:
  - **Data & Database Layer**: `src/data/`, `sql/`, `src/db/`, `docs/DATA.md`, `docs/data-model.md`
  - **Matching Pipeline (ML)**: `src/matching/`, `predictions/`, `docs/data-spec.md`, `docs/evaluation-and-error-analysis.md`
  - **API, Evaluation & Engineering**: `src/api/`, `scripts/`, `tests/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `README.md`, `docs/architecture-and-runbook.md`, `AI_USAGE.md`
