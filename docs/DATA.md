# Dataset Generation & Sealed Split (`DATA.md`)

## 1. Generation Overview

Synthetic patient records are generated deterministically by [`src/data/generator.py`](../src/data/generator.py) using `DATA_SEED=42` and `NUM_ENTITIES=85000`, producing **199,998 records** across **85,000 true patient entities** (1–4 records per entity, ~2.35 average).

### Source Distribution
| Source System | Records | Format & Noise Characteristics |
|---|---|---|
| `ehr_hospital` | 49,730 | ISO `YYYY-MM-DD` DOB & `record_date`, `(XXX) XXX-XXXX` phone, full `MEM-XXXXXXXX`, 3% typo rate |
| `claims_payer` | 50,079 | `MM/DD/YYYY` DOB & `record_date`, uppercase `"LAST, FIRST"` `raw_name`, 4.5% swapped first/last, partial member IDs |
| `pharmacy_rx` | 49,816 | `DD-MMM-YYYY` DOB & `record_date`, 18% nickname rate, omitted middle names, 18% stale/old address rate |
| `clinic_portal` | 50,373 | `DD/MM/YYYY` DOB (6% day/month swaps) & `record_date`, 12% typos, 15% missing phone, 12% missing address, 25% missing member ID |
| `telehealth_v5` (Phase 5 Kickoff) | Batch (1,800 eval records) | `YYYY/MM/DD` or `YYYY-MM-DD` DOB & `record_date`, introduces `email`, 35% missing address, 30% missing member ID |

### Lookalikes & Realism Noise
- **Twins (~4% of entities)**: Shared surname, identical DOB, shared street address/city/ZIP, and 80% shared phone number, with distinct first names, middle names, and member IDs.
- **Family Household Lookalikes (~4% of entities)**: Shared surname, address, and phone, with distinct first names and DOBs differing by 3–27 years.
- **Ground Truth Separation**: True `entity_id`, `is_twin`, `is_family_lookalike`, and `noise_tags` are written strictly to `data/ground_truth.csv` and split truth files — never included in `records.csv` or `source_record` table columns.
- **Early Sample**: `data/sample_5k.csv` captures the first 5,000 raw records for exploratory schema validation.

## 2. Known Gaps & Biases

1. **Synthesized Name & Street Vocabulary**: Curated lists (45 male / 43 female given names, ~110 surnames, 12 cities) create realistic phonetic bucket densities, though real-world regional surname skew and hyphenated/multi-word surnames are simplified.
2. **Email Pattern in Kickoff Source**: `telehealth_v5` emails follow `{first}.{last}{yy}@example.org`, making email a strong positive signal when present; real patient portals often contain shared family emails or work addresses.
3. **Missingness Correlation**: Missingness is sampled independently per field per source, whereas real clinical feeds can drop whole demographic blocks simultaneously.
4. **Training Slice Cap**: `train_pairwise_classifier` caps training at `max_train_records=50000` (from the 140,340-row `train` split) so the one-command setup finishes in ~2 minutes while still training on hundreds of thousands of blocked pairs.

## 3. Sealed Split Methodology

[`src/data/split.py`](../src/data/split.py) implements an **entity-disjoint** deterministic hash split using `SPLIT_SEED=20261215` (`sha256(f"{seed}:{entity_id}") % 100`):
- `0–9` -> `dev` (**8,571** entities, **20,208** records)
- `10–29` -> `sealed_test` (**16,881** entities, **39,450** records)
- `30–99` -> `train` (**59,548** entities, **140,340** records)

Because splitting hashes `entity_id`, zero entities span across splits. The split script and seed were committed to `main` prior to training or threshold tuning, and `sealed_test` was evaluated once via [`scripts/run_sealed_eval.py`](../scripts/run_sealed_eval.py).
