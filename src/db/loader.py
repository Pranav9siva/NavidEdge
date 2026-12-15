"""Parameterized batch loaders and query helpers for source_record, entities, and review queue."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from src.db.database import get_table_columns, is_postgres
from src.matching.normalize import clean_text, normalize_record

INSERT_RECORD_BASE_SQL = """
INSERT INTO source_record (
    record_id, source_system, raw_name, first_name, middle_name, last_name,
    dob, gender, phone, address_line, city, postal_code, member_id, record_date,
    first_norm, first_canonical, first_initial, middle_initial, last_norm,
    last_soundex, dob_iso, record_date_iso, birth_year, gender_norm, phone_norm,
    address_norm, city_norm, postal_norm, member_full, member_last4, split_name
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (record_id) DO NOTHING
"""

INSERT_RECORD_WITH_EMAIL_SQL = """
INSERT INTO source_record (
    record_id, source_system, raw_name, first_name, middle_name, last_name,
    dob, gender, phone, address_line, city, postal_code, member_id, record_date,
    first_norm, first_canonical, first_initial, middle_initial, last_norm,
    last_soundex, dob_iso, record_date_iso, birth_year, gender_norm, phone_norm,
    address_norm, city_norm, postal_norm, member_full, member_last4, split_name,
    email, email_norm
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (record_id) DO NOTHING
"""


def _has_email_column(conn: Any) -> bool:
    return "email_norm" in get_table_columns(conn, "source_record")


def record_to_row_tuple(
    raw: dict[str, Any],
    split_name: str,
    include_email: bool,
) -> tuple[Any, ...]:
    """Normalize a raw record dict and return a parameter tuple for insertion."""
    norm = normalize_record(raw)
    first_init = norm["first_canonical"][:1] or norm["first_norm"][:1]
    base = (
        str(raw.get("record_id", "")),
        str(raw.get("source_system", "")).strip().lower(),
        str(raw.get("raw_name") or ""),
        str(raw.get("first_name") or ""),
        str(raw.get("middle_name") or ""),
        str(raw.get("last_name") or ""),
        str(raw.get("dob") or ""),
        str(raw.get("gender") or ""),
        str(raw.get("phone") or ""),
        str(raw.get("address_line") or ""),
        str(raw.get("city") or ""),
        str(raw.get("postal_code") or ""),
        str(raw.get("member_id") or ""),
        str(raw.get("record_date") or ""),
        norm["first_norm"],
        norm["first_canonical"],
        first_init,
        norm["middle_initial"],
        norm["last_norm"],
        norm["last_soundex"],
        norm["dob_iso"],
        norm["record_date_iso"],
        norm["birth_year"],
        norm["gender_norm"],
        norm["phone_norm"],
        norm["address_norm"],
        norm["city_norm"],
        norm["postal_norm"],
        norm["member_full"],
        norm["member_last4"],
        split_name,
    )
    if include_email:
        return base + (str(raw.get("email") or ""), norm["email_norm"])
    return base


def insert_records(
    conn: Any,
    records: Iterable[dict[str, Any]],
    split_name: str = "train",
    batch_size: int = 5000,
) -> int:
    """Batch insert records into source_record using parameterized SQL."""
    has_email = _has_email_column(conn)
    sql = INSERT_RECORD_WITH_EMAIL_SQL if has_email else INSERT_RECORD_BASE_SQL
    batch: list[tuple[Any, ...]] = []
    inserted = 0

    for rec in records:
        batch.append(record_to_row_tuple(rec, split_name=split_name, include_email=has_email))
        if len(batch) >= batch_size:
            conn.executemany(sql, batch)
            inserted += len(batch)
            batch.clear()
    if batch:
        conn.executemany(sql, batch)
        inserted += len(batch)
    conn.commit()
    return inserted


def load_csv_split(
    conn: Any,
    csv_path: Path | str,
    split_name: str,
) -> int:
    """Load a CSV split file into source_record."""
    p = Path(csv_path)
    with p.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return insert_records(conn, reader, split_name=split_name)


def upsert_entities_and_links(
    conn: Any,
    entities: list[tuple[str, str, str, str]],
    links: list[tuple[str, str, float, str, str]],
) -> None:
    """Persist resolved entities and 1-to-1 record->entity links."""
    if entities:
        conn.executemany(
            """
            INSERT INTO entity (entity_id, canonical_first, canonical_last, dob_iso)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(entity_id) DO UPDATE SET
                canonical_first = excluded.canonical_first,
                canonical_last = excluded.canonical_last,
                dob_iso = excluded.dob_iso,
                updated_at = CURRENT_TIMESTAMP
            """,
            entities,
        )
    if links:
        conn.executemany(
            """
            INSERT INTO record_entity_link (record_id, entity_id, match_score, matcher_version, link_reason)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(record_id) DO UPDATE SET
                entity_id = excluded.entity_id,
                match_score = excluded.match_score,
                matcher_version = excluded.matcher_version,
                link_reason = excluded.link_reason,
                linked_at = CURRENT_TIMESTAMP
            """,
            links,
        )
    conn.commit()


def save_review_queue_items(
    conn: Any,
    items: list[tuple[str, str, float, str]],
) -> None:
    """Persist uncertain candidate pairs to review_queue with canonical ordering."""
    ordered = []
    for r1, r2, score, reason in items:
        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        if a != b:
            ordered.append((a, b, float(score), reason))
    if not ordered:
        return
    conn.executemany(
        """
        INSERT INTO review_queue (record_id_1, record_id_2, score, reason, status)
        VALUES (?, ?, ?, ?, 'pending')
        ON CONFLICT(record_id_1, record_id_2) DO UPDATE SET
            score = excluded.score,
            reason = excluded.reason
        """,
        ordered,
    )
    conn.commit()


def fetch_blocking_candidates(
    conn: Any,
    norm_rec: dict[str, Any],
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query indexed blocking candidates for an incoming normalized record."""
    has_email = _has_email_column(conn)
    first_init = norm_rec["first_canonical"][:1] or norm_rec["first_norm"][:1]
    rows_by_id: dict[str, dict[str, Any]] = {}

    queries: list[tuple[str, tuple[Any, ...]]] = []
    if norm_rec["last_soundex"] and norm_rec["birth_year"] is not None:
        queries.append((
            """
            SELECT sr.*, rel.entity_id AS linked_entity_id
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE sr.last_soundex = ? AND sr.birth_year = ?
            LIMIT ?
            """,
            (norm_rec["last_soundex"], norm_rec["birth_year"], limit),
        ))
    if norm_rec["dob_iso"] and first_init:
        queries.append((
            """
            SELECT sr.*, rel.entity_id AS linked_entity_id
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE sr.dob_iso = ? AND sr.first_initial = ?
            LIMIT ?
            """,
            (norm_rec["dob_iso"], first_init, limit),
        ))
    if norm_rec["phone_norm"]:
        queries.append((
            """
            SELECT sr.*, rel.entity_id AS linked_entity_id
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE sr.phone_norm = ?
            LIMIT ?
            """,
            (norm_rec["phone_norm"], limit),
        ))
    if norm_rec["member_last4"]:
        queries.append((
            """
            SELECT sr.*, rel.entity_id AS linked_entity_id
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE sr.member_last4 = ?
            LIMIT ?
            """,
            (norm_rec["member_last4"], limit),
        ))
    if has_email and norm_rec.get("email_norm"):
        queries.append((
            """
            SELECT sr.*, rel.entity_id AS linked_entity_id
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE sr.email_norm = ? AND sr.email_norm <> ''
            LIMIT ?
            """,
            (norm_rec["email_norm"], limit),
        ))

    for sql, params in queries:
        for row in conn.execute(sql, params).fetchall():
            d = dict(row)
            rows_by_id[d["record_id"]] = d
    return list(rows_by_id.values())


def fuzzy_search_by_name(
    conn: Any,
    query_name: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search source_record by normalized full name (pg_trgm GIN on Postgres, LIKE on SQLite)."""
    cleaned = clean_text(query_name)
    if not cleaned:
        return []
    if is_postgres(conn):
        rows = conn.execute(
            """
            SELECT sr.record_id, sr.source_system, sr.first_norm, sr.last_norm, sr.dob_iso,
                   rel.entity_id AS linked_entity_id,
                   similarity(sr.first_norm || ' ' || sr.last_norm, ?) AS sim
            FROM source_record sr
            LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
            WHERE (sr.first_norm || ' ' || sr.last_norm) % ?
            ORDER BY sim DESC
            LIMIT ?
            """,
            (cleaned, cleaned, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    tokens = cleaned.split()
    first_pat = f"{tokens[0]}%"
    last_pat = f"{tokens[-1]}%" if len(tokens) > 1 else "%"
    rows = conn.execute(
        """
        SELECT sr.record_id, sr.source_system, sr.first_norm, sr.last_norm, sr.dob_iso,
               rel.entity_id AS linked_entity_id
        FROM source_record sr
        LEFT JOIN record_entity_link rel ON rel.record_id = sr.record_id
        WHERE (sr.first_norm LIKE ? AND sr.last_norm LIKE ?)
           OR (sr.first_norm || ' ' || sr.last_norm) LIKE ?
        LIMIT ?
        """,
        (first_pat, last_pat, f"%{cleaned}%", limit),
    ).fetchall()
    return [dict(r) for r in rows]
