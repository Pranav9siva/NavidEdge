-- Track E: Patient Record Matching - Core PostgreSQL Schema
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS source_record (
    record_id       VARCHAR(64) PRIMARY KEY,
    source_system   VARCHAR(32) NOT NULL CHECK (source_system IN (
                        'ehr_hospital', 'claims_payer', 'pharmacy_rx', 'clinic_portal', 'telehealth_v5'
                    )),
    raw_name        TEXT,
    first_name      TEXT,
    middle_name     TEXT,
    last_name       TEXT,
    dob             VARCHAR(32),
    gender          VARCHAR(16),
    phone           VARCHAR(32),
    address_line    TEXT,
    city            TEXT,
    postal_code     VARCHAR(16),
    member_id       VARCHAR(64),
    record_date     VARCHAR(32),
    -- Normalized deterministic columns used for blocking & indexing
    first_norm      VARCHAR(128) NOT NULL DEFAULT '',
    first_canonical VARCHAR(128) NOT NULL DEFAULT '',
    first_initial   CHAR(1)      NOT NULL DEFAULT '',
    middle_initial  CHAR(1)      NOT NULL DEFAULT '',
    last_norm       VARCHAR(128) NOT NULL DEFAULT '',
    last_soundex    CHAR(4)      NOT NULL DEFAULT '',
    dob_iso         CHAR(10)     NOT NULL DEFAULT '',
    record_date_iso CHAR(10)     NOT NULL DEFAULT '',
    birth_year      INTEGER      CHECK (birth_year IS NULL OR (birth_year BETWEEN 1900 AND 2100)),
    gender_norm     CHAR(1)      NOT NULL DEFAULT 'U' CHECK (gender_norm IN ('M', 'F', 'U')),
    phone_norm      VARCHAR(16)  NOT NULL DEFAULT '',
    address_norm    TEXT         NOT NULL DEFAULT '',
    city_norm       VARCHAR(128) NOT NULL DEFAULT '',
    postal_norm     VARCHAR(10)  NOT NULL DEFAULT '',
    member_full     VARCHAR(64)  NOT NULL DEFAULT '',
    member_last4    CHAR(4)      NOT NULL DEFAULT '',
    split_name      VARCHAR(16)  NOT NULL DEFAULT 'train',
    ingested_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS entity (
    entity_id       VARCHAR(64) PRIMARY KEY,
    canonical_first VARCHAR(128) NOT NULL DEFAULT '',
    canonical_last  VARCHAR(128) NOT NULL DEFAULT '',
    dob_iso         CHAR(10)     NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- A source record belongs to AT MOST ONE entity (enforced by PRIMARY KEY on record_id)
CREATE TABLE IF NOT EXISTS record_entity_link (
    record_id       VARCHAR(64) PRIMARY KEY REFERENCES source_record(record_id) ON DELETE CASCADE,
    entity_id       VARCHAR(64) NOT NULL REFERENCES entity(entity_id) ON DELETE CASCADE,
    match_score     DOUBLE PRECISION NOT NULL CHECK (match_score >= 0.0 AND match_score <= 1.0),
    matcher_version VARCHAR(64) NOT NULL,
    link_reason     VARCHAR(128) NOT NULL DEFAULT 'classifier',
    linked_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS review_queue (
    review_id       BIGSERIAL PRIMARY KEY,
    record_id_1     VARCHAR(64) NOT NULL REFERENCES source_record(record_id) ON DELETE CASCADE,
    record_id_2     VARCHAR(64) NOT NULL REFERENCES source_record(record_id) ON DELETE CASCADE,
    score           DOUBLE PRECISION NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
    reason          TEXT NOT NULL,
    status          VARCHAR(16) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'merged', 'rejected')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_review_pair UNIQUE (record_id_1, record_id_2),
    CONSTRAINT chk_review_order CHECK (record_id_1 < record_id_2)
);
