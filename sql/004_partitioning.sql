-- Track E: Stretch Partitioning Design (PostgreSQL)
-- Partitioning by source_system isolates per-source ingest and enables partition pruning
-- when querying a single source, at the expense of scanning all partitions for cross-source matching.

CREATE TABLE IF NOT EXISTS source_record_partitioned (
    record_id       VARCHAR(64) NOT NULL,
    source_system   VARCHAR(32) NOT NULL,
    first_norm      VARCHAR(128) NOT NULL DEFAULT '',
    last_norm       VARCHAR(128) NOT NULL DEFAULT '',
    last_soundex    CHAR(4)      NOT NULL DEFAULT '',
    dob_iso         CHAR(10)     NOT NULL DEFAULT '',
    birth_year      INTEGER,
    PRIMARY KEY (source_system, record_id)
) PARTITION BY LIST (source_system);

CREATE TABLE IF NOT EXISTS sr_part_ehr PARTITION OF source_record_partitioned FOR VALUES IN ('ehr_hospital');
CREATE TABLE IF NOT EXISTS sr_part_claims PARTITION OF source_record_partitioned FOR VALUES IN ('claims_payer');
CREATE TABLE IF NOT EXISTS sr_part_rx PARTITION OF source_record_partitioned FOR VALUES IN ('pharmacy_rx');
CREATE TABLE IF NOT EXISTS sr_part_portal PARTITION OF source_record_partitioned FOR VALUES IN ('clinic_portal');
CREATE TABLE IF NOT EXISTS sr_part_telehealth PARTITION OF source_record_partitioned FOR VALUES IN ('telehealth_v5');

-- Note: Single-source queries prune to 1 partition:
-- EXPLAIN ANALYZE SELECT * FROM source_record_partitioned WHERE source_system = 'ehr_hospital' AND last_soundex = 'S530';
-- Cross-source blocking (patient records spanning EHR + Pharmacy) cannot prune on source_system,
-- requiring an Append across all 5 partitions unless partitioned by last_soundex hash instead.
