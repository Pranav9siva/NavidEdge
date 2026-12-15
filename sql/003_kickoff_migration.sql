-- Track E: Kickoff Phase 5 Migration
-- Adds email & email_norm for the 5th source (telehealth_v5) and email-based blocking/lookup
-- without rewriting existing tables.

ALTER TABLE source_record
    ADD COLUMN IF NOT EXISTS email TEXT NOT NULL DEFAULT '';

ALTER TABLE source_record
    ADD COLUMN IF NOT EXISTS email_norm VARCHAR(254) NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS idx_sr_email_norm
    ON source_record (email_norm)
    WHERE email_norm <> '';
