-- Reference PostgreSQL EXPLAIN ANALYZE queries (run before and after 002_indexes.sql)

-- Q1: Phonetic surname + birth year blocking lookup
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, first_norm, last_norm, dob_iso, phone_norm, address_norm
FROM source_record
WHERE last_soundex = 'S530' AND birth_year = 1985;

-- Q2: Phone blocking lookup
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, first_norm, last_norm, dob_iso
FROM source_record
WHERE phone_norm = '5552345678';

-- Q3: Fuzzy trigram name lookup
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, first_norm, last_norm, dob_iso,
       similarity(first_norm || ' ' || last_norm, 'william smith') AS sim
FROM source_record
WHERE (first_norm || ' ' || last_norm) % 'william smith'
ORDER BY sim DESC
LIMIT 20;
