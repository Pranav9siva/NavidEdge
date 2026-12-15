-- Track E: Blocking & Lookup Indexes
-- Composite B-tree for phonetic surname + birth year blocking
CREATE INDEX IF NOT EXISTS idx_sr_soundex_byear
    ON source_record (last_soundex, birth_year);

-- Composite B-tree for exact DOB + first initial blocking
CREATE INDEX IF NOT EXISTS idx_sr_dob_first_init
    ON source_record (dob_iso, first_initial);

-- B-tree for phone blocking
CREATE INDEX IF NOT EXISTS idx_sr_phone
    ON source_record (phone_norm);

-- B-tree for member ID last-4 blocking
CREATE INDEX IF NOT EXISTS idx_sr_member_last4
    ON source_record (member_last4);

-- Trigram GIN index for fuzzy name lookup / API search
CREATE INDEX IF NOT EXISTS idx_sr_fullname_trgm
    ON source_record USING gin ((first_norm || ' ' || last_norm) gin_trgm_ops);

-- Foreign-key helper index for entity lookups
CREATE INDEX IF NOT EXISTS idx_rel_entity_id
    ON record_entity_link (entity_id);
