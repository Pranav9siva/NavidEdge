# AI Usage Log (`AI_USAGE.md`)

## Tools Used
- **Antigravity AI Agent**: Used for scaffolding project structure, data generator, SQL schema/migrations, matching pipeline modules, Flask API, unit tests, and documentation.
- **Verification Discipline**: Every generated module was verified via `unittest` (`tests/`), end-to-end execution (`scripts/run_pipeline.py`), `EXPLAIN QUERY PLAN` output inspection, and cross-checking docs against actual JSON artifacts.

## 3 Places the Agent Was Wrong & How We Caught Them

1. **Partial vs. Full B-tree Indexes Under Parameterized Queries (`src/db/database.py`)**
   - **What happened**: Initially, adding `WHERE col <> ''` partial predicates to all blocking indexes caused SQLite to fall back to `SCAN source_record` (`44.3 ms`) on `Q1`–`Q4` because parameterized `?` bindings cannot guarantee `? <> ''` at prepare time. Later, `idx_sr_email_norm` hit the opposite issue: because `email_norm` is empty on all 199,852 4-source rows when `ANALYZE` runs, a non-partial index caused SQLite to estimate 100% row selectivity and fall back to `SCAN source_record`.
   - **How we caught it**: Running `EXPLAIN QUERY PLAN` in [`src/db/benchmark_queries.py`](src/db/benchmark_queries.py) on the full `source_record` table caught both regressions (`SCAN source_record`).
   - **Fix**: Kept `Q1`–`Q4` as full B-tree indexes (matching non-null/populated blocking columns) and made `idx_sr_email_norm` a partial index (`WHERE email_norm <> ''`) paired with `AND email_norm <> ''` in the parameterized SQL query, restoring `SEARCH source_record USING INDEX ...` across all 5 blocking queries.

2. **PowerShell Command Chaining & Unavailable Local Tooling Assumptions**
   - **What happened**: Initial environment assumptions expected `docker`, `pytest`, and `&&` chaining in PowerShell 5.1; running the commands revealed Docker/pytest were absent on the host and `&&` caused a PowerShell parser error.
   - **How we caught it**: Verified installed binaries and Python modules directly before coding (`python -m pip list`, `docker --version`, `pytest --version`).
   - **Fix**: Targeted stdlib `unittest` + `Flask` + `sqlite3` for zero-dependency local execution while retaining `Dockerfile`, `docker-compose.yml`, and PostgreSQL `sql/` migrations for containerized deployment.

3. **Naive Connected Components Chaining False Merges (`src/matching/grouping.py`)**
   - **What happened**: Standard graph connected components merged valid edges `A~B` and `B~C` even when `A` and `C` had conflicting identifiers or twin signals, producing **20 false merges** on `dev`.
   - **How we caught it**: Comparing `connected_components_naive` against ground truth on `dev` surfaced 20 false-positive pairs despite high pair precision.
   - **Fix**: Implemented greedy score-descending conflict-aware clustering (`cluster_records`) with explicit twin/family/member-ID conflict checks, reducing false merges on `dev` from **20 to 0**.
