# Data Model, Constraints, Indexes, and Query Plans

## 1. Relational Schema & Store Choice

We chose a **relational store (SQLite for zero-setup local execution, PostgreSQL 16 + `pg_trgm` for containerized serving)** because blocking lookups (`(last_soundex, birth_year)`, `(dob_iso, first_initial)`, `phone_norm`, `member_last4`, `email_norm`) are exact/range equality predicates over structured normalized columns, and 1-to-1 record-to-entity integrity (`PRIMARY KEY (record_id)` on `record_entity_link`) plus conflict-pair deduplication (`UNIQUE (record_id_1, record_id_2)`) are enforced natively by relational constraints.

Defined in [`sql/001_schema.sql`](../sql/001_schema.sql) (PostgreSQL) and mirrored with identical constraints in [`src/db/database.py`](../src/db/database.py) (SQLite):

- **`source_record`** (immutable raw + deterministic normalized columns, including `record_date` / `record_date_iso`):
  - `PRIMARY KEY (record_id)`
  - `CHECK (source_system IN ('ehr_hospital', 'claims_payer', 'pharmacy_rx', 'clinic_portal', 'telehealth_v5'))`
  - `CHECK (gender_norm IN ('M', 'F', 'U'))`
  - `CHECK (birth_year IS NULL OR (birth_year BETWEEN 1900 AND 2100))`
- **`entity`** (resolved patient personas):
  - `PRIMARY KEY (entity_id)`
- **`record_entity_link`** (strict 1-to-1 assignment from source record to entity):
  - `PRIMARY KEY (record_id)` + `REFERENCES source_record(record_id)` guarantees a source record belongs to **at most one** entity.
  - `CHECK (match_score >= 0.0 AND match_score <= 1.0)`
- **`review_queue`** (uncertain or conflict-blocked candidate pairs):
  - `UNIQUE (record_id_1, record_id_2)` and `CHECK (record_id_1 < record_id_2)` prevent duplicate mirrored pairs.
  - `CHECK (status IN ('pending', 'merged', 'rejected'))`

### Kickoff Phase 5 Migration ([`sql/003_kickoff_migration.sql`](../sql/003_kickoff_migration.sql))
Adds `email`, `email_norm`, and partial index `idx_sr_email_norm` (`WHERE email_norm <> ''`) via `ALTER TABLE source_record ADD COLUMN ...` with zero table rewrite and full backward compatibility for existing 4-source rows.

## 2. Index Strategy & Query Plan Verification

Blocking indexes are defined in [`sql/002_indexes.sql`](../sql/002_indexes.sql) and benchmarked directly against the loaded **200,048-row** `source_record` table via [`src/db/benchmark_queries.py`](../src/db/benchmark_queries.py) (`index_build_ms = 2127.7 ms`):

| Query | Before Plan | Before Avg (ms) | After Plan | After Avg (ms) | Speedup |
|---|---|---|---|---|---|
| `Q1_soundex_birth_year` | `SCAN source_record` | 176.265 | `SEARCH source_record USING INDEX idx_sr_soundex_byear (last_soundex=? AND birth_year=?)` | 0.400 | **440.7x** |
| `Q2_dob_first_initial` | `SCAN source_record` | 177.245 | `SEARCH source_record USING INDEX idx_sr_dob_first_init (dob_iso=? AND first_initial=?)` | 0.075 | **2,363.3x** |
| `Q3_phone_lookup` | `SCAN source_record` | 187.311 | `SEARCH source_record USING INDEX idx_sr_phone (phone_norm=?)` | 0.096 | **1,951.2x** |
| `Q4_member_last4_lookup` | `SCAN source_record` | 201.677 | `SEARCH source_record USING INDEX idx_sr_member_last4 (member_last4=?)` | 0.164 | **1,229.7x** |
| `Q5_email_lookup` | `SCAN source_record` | 180.962 | `SEARCH source_record USING INDEX idx_sr_email_norm (email_norm=?)` | 0.064 | **2,827.5x** |

- `idx_sr_fullname_trgm` (PostgreSQL `pg_trgm` GIN index in `sql/002_indexes.sql`) powers `GET /search?q=...` via `fuzzy_search_by_name()` in [`src/db/loader.py`](../src/db/loader.py) (`sql/explain_plans.sql` Q3; local SQLite uses a normalized `LIKE` fallback).

### Partial vs. Full Index Design
- Initial designs used `WHERE last_soundex <> ''` partial predicates on `Q1`–`Q4`, which caused SQLite to fall back to `SCAN source_record` because `?` parameters cannot prove `<> ''` at prepare time unless repeated in the query. Full B-tree indexes restored `SEARCH ... USING INDEX` on `Q1`–`Q4`.
- Conversely, `email_norm` is empty (`''`) across all 199,998 initial 4-source rows, so a non-partial index caused `ANALYZE` statistics to estimate 100% row selectivity and fall back to `SCAN`. Making `idx_sr_email_norm` partial (`WHERE email_norm <> ''`) paired with `AND email_norm <> ''` in the parameterized query in [`src/db/loader.py`](../src/db/loader.py) and [`src/db/benchmark_queries.py`](../src/db/benchmark_queries.py) ensures index usage (`2,827.5x` speedup) even when most rows lack emails.

## 3. Partitioning Rationale ([`sql/004_partitioning.sql`](../sql/004_partitioning.sql))

PostgreSQL list partitioning by `source_system` (`ehr_hospital`, `claims_payer`, `pharmacy_rx`, `clinic_portal`, `telehealth_v5`) isolates per-source bulk loads and enables partition pruning when querying a single source. However, **cross-source patient matching** (e.g., matching a `telehealth_v5` record against `ehr_hospital` + `pharmacy_rx`) cannot prune on `source_system`, forcing an `Append` scan/index probe across all 5 partitions. Therefore, the operational table keeps global composite indexes while `004_partitioning.sql` documents the list-partition trade-off.
