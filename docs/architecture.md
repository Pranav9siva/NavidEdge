# Track E — System Architecture

This document outlines the component architecture, database schema boundaries, API surface, and team ownership map for the **Patient Record Matching** project.

## 1. High-Level Component Diagram

```mermaid
flowchart TB
    subgraph Sources["1. Multi-Source Inputs (5 Formats)"]
        S1["ehr_hospital (ISO DOB, full member_id)"]
        S2["claims_payer (MM/DD/YYYY, LAST FIRST)"]
        S3["pharmacy_rx (DD-MMM-YYYY, nicknames, stale addr)"]
        S4["clinic_portal (DD/MM/YYYY, typos, missing fields)"]
        S5["telehealth_v5 (Kickoff 5th source + email)"]
    end

    subgraph DataLayer["2. Data & Database Layer (Member 1)"]
        GEN["src/data/generator.py<br/>199,998 records / 85,000 entities"]
        SPL["src/data/split.py<br/>Entity-disjoint hash split (seed 20261215)"]
        DB["src/db/database.py + sql/<br/>source_record, entity, record_entity_link, review_queue"]
        IDX["Blocking B-Tree Indexes<br/>(last_soundex, birth_year), (dob_iso, first_initial), phone, member_last4, email"]
    end

    subgraph MatchingLayer["3. Matching Pipeline (Member 2)"]
        NORM["src/matching/normalize.py<br/>Canonical names, Soundex, ISO DOB, phone, addr, email"]
        BLK["src/matching/blocking.py<br/>6-pass blocking (99.96% pair reduction)"]
        FEAT["src/matching/features.py<br/>24 features + twin/family risk flags"]
        SC["baseline.py (Level 1 Rules)<br/>classifier.py (Level 2 GBDT)"]
        GRP["src/matching/grouping.py<br/>Conflict-aware clustering + link_incremental_record"]
    end

    subgraph EngineeringLayer["4. API, Evaluation & Engineering (Member 3)"]
        API["src/api/app.py (Flask)<br/>/health /version /docs /match /ingest /search /review-queue"]
        EVAL["evaluate.py + error_analysis.py<br/>Pairwise P/R/F1 & error audit"]
        SEAL["scripts/run_sealed_eval.py<br/>Single-run sealed_test predictions"]
    end

    Sources --> GEN --> SPL --> DB --> IDX
    DB --> NORM --> BLK --> FEAT --> SC --> GRP
    GRP -->|"High-confidence links"| DB
    GRP -->|"Uncertain / lookalike conflicts"| DB
    GRP --> EVAL --> SEAL
    API <-->|"Parameterized SQL blocking"| DB
    API --> NORM
    API --> GRP
```

## 2. Core Layers & Modules

### Data & Storage Layer (`src/data/`, `sql/`, `src/db/`)
- **Synthetic Generator ([`src/data/generator.py`](../src/data/generator.py))**: Produces 199,998 records across 85,000 entities with realistic multi-source formatting, missingness, noise, ~4% twins, and ~4% family household lookalikes.
- **Sealed Split ([`src/data/split.py`](../src/data/split.py))**: Deterministic SHA-256 entity-disjoint split (`train`: 140,340; `dev`: 20,208; `sealed_test`: 39,450).
- **Database & Schema ([`sql/001_schema.sql`](../sql/001_schema.sql), [`src/db/database.py`](../src/db/database.py))**:
  - `source_record`: Immutable raw inputs + normalized deterministic blocking columns.
  - `entity`: Canonical resolved patient personas.
  - `record_entity_link`: `PRIMARY KEY (record_id)` enforces that every source record belongs to at most one entity.
  - `review_queue`: Stores uncertain or conflict-blocked candidate pairs (`record_id_1 < record_id_2`) with human-readable reasons.
- **Indexes ([`sql/002_indexes.sql`](../sql/002_indexes.sql), [`src/db/benchmark_queries.py`](../src/db/benchmark_queries.py))**: Composite B-tree indexes `(last_soundex, birth_year)` and `(dob_iso, first_initial)` plus `phone_norm`, `member_last4`, partial `email_norm`, and PostgreSQL `pg_trgm` GIN index.

### Matching & Clustering Layer (`src/matching/`)
- **Normalization ([`normalize.py`](../src/matching/normalize.py))**: Shared identically between batch training and live API inference.
- **Blocking ([`blocking.py`](../src/matching/blocking.py))**: Six blocking passes capturing 99.84% of true `dev` pairs (99.85% `sealed_test`).
- **Feature Engineering ([`features.py`](../src/matching/features.py))**: 24 similarity and conflict features including Jaro-Winkler, nickname match, swapped-name similarity, swapped day/month DOB detection, `twin_risk_flag`, and `family_risk_flag`.
- **Scoring ([`baseline.py`](../src/matching/baseline.py), [`classifier.py`](../src/matching/classifier.py))**: Level 1 weighted rule baseline (`F1=0.9980` on `dev`) vs. Level 2 `HistGradientBoostingClassifier` (`F1=0.9981` on `dev`, `F1=0.9977` on `sealed_test`).
- **Conflict-Aware Grouping ([`grouping.py`](../src/matching/grouping.py))**: Score-descending clustering that blocks transitive false merges (`FP=0` on `dev` vs. `FP=12` with naive connected components) and powers live incremental linking (`link_incremental_record`).

### Serving & Engineering Layer (`src/api/`, `scripts/`, `tests/`)
- **Flask REST API ([`src/api/app.py`](../src/api/app.py))**: Exposes `/health`, `/version`, `/openapi.json`, `/docs`, `/match`, `/ingest`, `/search`, `/review-queue`, and `/review-queue/<id>/resolve` using strictly parameterized SQL queries across SQLite and PostgreSQL.
- **Evaluation & Verification ([`evaluate.py`](../src/matching/evaluate.py), [`tests/`](../tests/test_api.py))**: $O(N)$ contingency-table pairwise metrics and 17 unit/API tests.

## 3. Teammate Ownership Map

| Member | Focus Area | Owned Modules & Docs |
|---|---|---|
| **Member 1** | Data & Database Layer | `src/data/`, `sql/`, `src/db/`, `docs/DATA.md`, `docs/data-model.md` |
| **Member 2** | Matching Pipeline (ML) | `src/matching/`, `predictions/`, `docs/data-spec.md`, `docs/evaluation-and-error-analysis.md` |
| **Member 3** | API, Evaluation & Engineering | `src/api/`, `scripts/`, `tests/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `README.md`, `docs/architecture.md`, `docs/flow.md`, `AI_USAGE.md` |
