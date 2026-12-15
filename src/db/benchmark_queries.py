"""Run real before/after EXPLAIN QUERY PLAN and execution-time benchmarks on source_record."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.db.database import create_blocking_indexes, drop_blocking_indexes, get_table_columns

CORE_BENCHMARK_QUERIES: list[tuple[str, str, tuple[Any, ...]]] = [
    (
        "Q1_soundex_birth_year",
        "SELECT record_id, first_norm, last_norm, dob_iso FROM source_record WHERE last_soundex = ? AND birth_year = ?",
        ("S530", 1985),
    ),
    (
        "Q2_dob_first_initial",
        "SELECT record_id, first_norm, last_norm, phone_norm FROM source_record WHERE dob_iso = ? AND first_initial = ?",
        ("1985-04-09", "w"),
    ),
    (
        "Q3_phone_lookup",
        "SELECT record_id, first_norm, last_norm, dob_iso FROM source_record WHERE phone_norm = ?",
        ("5552345678",),
    ),
    (
        "Q4_member_last4_lookup",
        "SELECT record_id, first_norm, last_norm, member_full FROM source_record WHERE member_last4 = ?",
        ("1042",),
    ),
]

EMAIL_BENCHMARK_QUERY: tuple[str, str, tuple[Any, ...]] = (
    "Q5_email_lookup",
    "SELECT record_id, first_norm, last_norm, dob_iso FROM source_record WHERE email_norm = ? AND email_norm <> ''",
    ("sarah.connor@example.org",),
)


def _run_suite(conn: Any, queries: list[tuple[str, str, tuple[Any, ...]]], repeats: int = 5) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name, sql, params in queries:
        plan_rows = conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
        plan = [dict(r) for r in plan_rows]
        plan_details = [r["detail"] for r in plan]

        timings_ms: list[float] = []
        row_count = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            rows = conn.execute(sql, params).fetchall()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            row_count = len(rows)

        results[name] = {
            "sql": sql,
            "params": list(params),
            "row_count": row_count,
            "avg_ms": round(sum(timings_ms) / len(timings_ms), 3),
            "min_ms": round(min(timings_ms), 3),
            "plan": plan_details,
        }
    return results


def benchmark_indexes(conn: Any, out_path: Path | str | None = None) -> dict[str, Any]:
    """Measure query plans & latencies before and after creating blocking indexes."""
    total_rows = conn.execute("SELECT COUNT(*) FROM source_record").fetchone()[0]
    queries = list(CORE_BENCHMARK_QUERIES)
    if "email_norm" in get_table_columns(conn, "source_record"):
        queries.append(EMAIL_BENCHMARK_QUERY)

    drop_blocking_indexes(conn)
    before = _run_suite(conn, queries)

    t0 = time.perf_counter()
    create_blocking_indexes(conn)
    index_build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    conn.execute("ANALYZE")
    conn.commit()

    after = _run_suite(conn, queries)

    comparison: dict[str, Any] = {}
    for name, _, _ in queries:
        b_ms = before[name]["avg_ms"]
        a_ms = after[name]["avg_ms"]
        speedup = round(b_ms / max(a_ms, 0.001), 1)
        comparison[name] = {
            "before_ms": b_ms,
            "after_ms": a_ms,
            "speedup_x": speedup,
            "before_plan": before[name]["plan"],
            "after_plan": after[name]["plan"],
            "rows_matched": after[name]["row_count"],
        }

    report = {
        "row_count": total_rows,
        "index_build_ms": index_build_ms,
        "queries": comparison,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
