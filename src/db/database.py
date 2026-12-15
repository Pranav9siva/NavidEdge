"""Parameterized SQLite & PostgreSQL database layer with shared schema & constraints."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SQL_DIR = Path(__file__).resolve().parent.parent.parent / "sql"

SQLITE_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS source_record (
        record_id       TEXT PRIMARY KEY,
        source_system   TEXT NOT NULL CHECK (source_system IN (
                            'ehr_hospital', 'claims_payer', 'pharmacy_rx', 'clinic_portal', 'telehealth_v5'
                        )),
        raw_name        TEXT NOT NULL DEFAULT '',
        first_name      TEXT NOT NULL DEFAULT '',
        middle_name     TEXT NOT NULL DEFAULT '',
        last_name       TEXT NOT NULL DEFAULT '',
        dob             TEXT NOT NULL DEFAULT '',
        gender          TEXT NOT NULL DEFAULT '',
        phone           TEXT NOT NULL DEFAULT '',
        address_line    TEXT NOT NULL DEFAULT '',
        city            TEXT NOT NULL DEFAULT '',
        postal_code     TEXT NOT NULL DEFAULT '',
        member_id       TEXT NOT NULL DEFAULT '',
        record_date     TEXT NOT NULL DEFAULT '',
        first_norm      TEXT NOT NULL DEFAULT '',
        first_canonical TEXT NOT NULL DEFAULT '',
        first_initial   TEXT NOT NULL DEFAULT '',
        middle_initial  TEXT NOT NULL DEFAULT '',
        last_norm       TEXT NOT NULL DEFAULT '',
        last_soundex    TEXT NOT NULL DEFAULT '',
        dob_iso         TEXT NOT NULL DEFAULT '',
        record_date_iso TEXT NOT NULL DEFAULT '',
        birth_year      INTEGER CHECK (birth_year IS NULL OR (birth_year BETWEEN 1900 AND 2100)),
        gender_norm     TEXT NOT NULL DEFAULT 'U' CHECK (gender_norm IN ('M', 'F', 'U')),
        phone_norm      TEXT NOT NULL DEFAULT '',
        address_norm    TEXT NOT NULL DEFAULT '',
        city_norm       TEXT NOT NULL DEFAULT '',
        postal_norm     TEXT NOT NULL DEFAULT '',
        member_full     TEXT NOT NULL DEFAULT '',
        member_last4    TEXT NOT NULL DEFAULT '',
        split_name      TEXT NOT NULL DEFAULT 'train',
        ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS entity (
        entity_id       TEXT PRIMARY KEY,
        canonical_first TEXT NOT NULL DEFAULT '',
        canonical_last  TEXT NOT NULL DEFAULT '',
        dob_iso         TEXT NOT NULL DEFAULT '',
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS record_entity_link (
        record_id       TEXT PRIMARY KEY REFERENCES source_record(record_id) ON DELETE CASCADE,
        entity_id       TEXT NOT NULL REFERENCES entity(entity_id) ON DELETE CASCADE,
        match_score     REAL NOT NULL CHECK (match_score >= 0.0 AND match_score <= 1.0),
        matcher_version TEXT NOT NULL,
        link_reason     TEXT NOT NULL DEFAULT 'classifier',
        linked_at       TEXT NOT NULL DEFAULT (datetime('now'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS review_queue (
        review_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id_1     TEXT NOT NULL REFERENCES source_record(record_id) ON DELETE CASCADE,
        record_id_2     TEXT NOT NULL REFERENCES source_record(record_id) ON DELETE CASCADE,
        score           REAL NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
        reason          TEXT NOT NULL,
        status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'merged', 'rejected')),
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        UNIQUE (record_id_1, record_id_2),
        CHECK (record_id_1 < record_id_2)
    )
    """,
]

SQLITE_INDEX_STATEMENTS = [
    """
    CREATE INDEX IF NOT EXISTS idx_sr_soundex_byear
        ON source_record (last_soundex, birth_year)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sr_dob_first_init
        ON source_record (dob_iso, first_initial)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sr_phone
        ON source_record (phone_norm)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sr_member_last4
        ON source_record (member_last4)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rel_entity_id
        ON record_entity_link (entity_id)
    """,
]

SQLITE_DROP_INDEX_STATEMENTS = [
    "DROP INDEX IF EXISTS idx_sr_soundex_byear",
    "DROP INDEX IF EXISTS idx_sr_dob_first_init",
    "DROP INDEX IF EXISTS idx_sr_phone",
    "DROP INDEX IF EXISTS idx_sr_member_last4",
    "DROP INDEX IF EXISTS idx_rel_entity_id",
    "DROP INDEX IF EXISTS idx_sr_email_norm",
]


class PostgresCompatConnection:
    """Thin wrapper translating '?' placeholders to '%s' for psycopg connections."""

    backend = "postgres"

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        pg_sql = sql.replace("?", "%s")
        return self._conn.execute(pg_sql, params)

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        pg_sql = sql.replace("?", "%s")
        with self._conn.cursor() as cur:
            cur.executemany(pg_sql, seq_of_params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def is_postgres(conn: Any) -> bool:
    """Return True if connection is backed by PostgreSQL."""
    return getattr(conn, "backend", "sqlite") == "postgres"


def get_connection(
    db_path: Path | str,
    backend: str = "sqlite",
    database_url: str | None = None,
) -> Any:
    """Open a SQLite or PostgreSQL connection with constraints enabled."""
    if backend == "postgres":
        if not database_url:
            raise ValueError("DATABASE_URL is required when DB_BACKEND=postgres.")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for DB_BACKEND=postgres. Install psycopg[binary]."
            ) from exc
        pg_conn = psycopg.connect(database_url, row_factory=dict_row)
        return PostgresCompatConnection(pg_conn)

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def db_session(
    db_path: Path | str,
    backend: str = "sqlite",
    database_url: str | None = None,
) -> Iterator[Any]:
    """Context manager yielding a DB connection that commits or rolls back cleanly."""
    conn = get_connection(db_path, backend=backend, database_url=database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _exec_sql_file(conn: PostgresCompatConnection, path: Path) -> None:
    sql_text = path.read_text(encoding="utf-8")
    for stmt in sql_text.split(";"):
        clean = stmt.strip()
        if clean:
            conn._conn.execute(clean)


def apply_schema(conn: Any) -> None:
    """Create core tables and constraints if they do not exist."""
    if is_postgres(conn):
        _exec_sql_file(conn, SQL_DIR / "001_schema.sql")
        conn.commit()
        return
    for stmt in SQLITE_SCHEMA_STATEMENTS:
        conn.execute(stmt)
    conn.commit()


def get_table_columns(conn: Any, table_name: str = "source_record") -> set[str]:
    """Return column names for a table across SQLite or PostgreSQL."""
    if is_postgres(conn):
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
            (table_name,),
        ).fetchall()
        return {r["column_name"] for r in rows}
    if table_name == "source_record":
        rows = conn.execute("PRAGMA table_info(source_record)").fetchall()
    elif table_name == "entity":
        rows = conn.execute("PRAGMA table_info(entity)").fetchall()
    elif table_name == "record_entity_link":
        rows = conn.execute("PRAGMA table_info(record_entity_link)").fetchall()
    else:
        rows = conn.execute("PRAGMA table_info(review_queue)").fetchall()
    return {row["name"] for row in rows}


def create_blocking_indexes(conn: Any) -> None:
    """Create composite and partial blocking indexes."""
    if is_postgres(conn):
        _exec_sql_file(conn, SQL_DIR / "002_indexes.sql")
        if "email_norm" in get_table_columns(conn, "source_record"):
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sr_email_norm
                    ON source_record (email_norm)
                    WHERE email_norm <> ''
                """
            )
        conn.commit()
        return

    for stmt in SQLITE_INDEX_STATEMENTS:
        conn.execute(stmt)
    cols = get_table_columns(conn, "source_record")
    if "email_norm" in cols:
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_sr_email_norm
                ON source_record (email_norm)
                WHERE email_norm <> ''
            """
        )
    conn.commit()


def drop_blocking_indexes(conn: Any) -> None:
    """Drop blocking indexes (used for before/after EXPLAIN benchmarking)."""
    for stmt in SQLITE_DROP_INDEX_STATEMENTS:
        conn.execute(stmt)
    if is_postgres(conn):
        conn.execute("DROP INDEX IF EXISTS idx_sr_fullname_trgm")
    conn.commit()


def apply_kickoff_migration(conn: Any) -> None:
    """Apply Phase 5 kickoff migration adding email & email_norm without table rewrite."""
    if is_postgres(conn):
        _exec_sql_file(conn, SQL_DIR / "003_kickoff_migration.sql")
        conn.commit()
        return

    cols = get_table_columns(conn, "source_record")
    if "email" not in cols:
        conn.execute("ALTER TABLE source_record ADD COLUMN email TEXT NOT NULL DEFAULT ''")
    if "email_norm" not in cols:
        conn.execute("ALTER TABLE source_record ADD COLUMN email_norm TEXT NOT NULL DEFAULT ''")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_sr_email_norm
            ON source_record (email_norm)
            WHERE email_norm <> ''
        """
    )
    conn.commit()
