# Track E — Patient Record Data Specification

This document defines the canonical schema, source-specific formats, noise distributions, nickname dictionary, and lookalike (twin/family) rules shared between the synthetic data generator (`src/data/generator.py`) and the normalization & matching pipeline (`src/matching/normalize.py`).

## 1. Canonical Fields

| Field | Description | Example |
|---|---|---|
| `record_id` | Globally unique source record ID | `REC_000042` |
| `source_system` | Origin system identifier | `ehr_hospital` |
| `raw_name` | Optional combined display name (source-dependent) | `"DOE, JANE M"` |
| `first_name` | Given name (may contain typos, nicknames, or swaps) | `Jane` |
| `middle_name` | Middle name or initial (nullable) | `M` |
| `last_name` | Family surname | `Doe` |
| `dob` | Date of birth in source-specific format | `1985-04-09` |
| `gender` | `M`, `F`, `U`, or full word (`Male`/`Female`) | `F` |
| `phone` | Phone number in varied formatting (nullable) | `(555) 234-5678` |
| `address_line` | Street address (nullable) | `742 Evergreen Ter` |
| `city` | City name (nullable) | `Springfield` |
| `postal_code` | 5-digit ZIP / postal code (nullable) | `62704` |
| `member_id` | Payer/patient member ID (full or partial, nullable) | `MEM-48291042` |
| `record_date` | Source event/record date in source-specific format | `2025-03-14` |
| `email` | Patient email (added in Kickoff Phase 5 migration, nullable) | `jane.doe@example.org` |

## 2. Source System Formats

### Core 4 Sources (Initial)
1. **`ehr_hospital`**:
   - DOB: `YYYY-MM-DD`
   - Name: Separate `first_name`, `middle_name`, `last_name`
   - Gender: `M` / `F`
   - Phone: `(XXX) XXX-XXXX`
   - Member ID: Full `MEM-XXXXXXXX`
   - Lowest typo rate (3%), lowest missingness
2. **`claims_payer`**:
   - DOB: `MM/DD/YYYY`
   - Name: Uppercase; `raw_name` formatted `"LAST, FIRST"` (6% chance of swapped `first_name`/`last_name`)
   - Gender: `Male` / `Female`
   - Phone: `XXXXXXXXXX`
   - Member ID: Often partial (`****XXXX` or last 5 digits)
3. **`pharmacy_rx`**:
   - DOB: `DD-MMM-YYYY` (e.g. `09-Apr-1985`)
   - Name: Frequent nicknames (18%), `middle_name` usually omitted
   - Phone: `XXX-XXX-XXXX`
   - Address: Higher stale/old-address rate (18%)
4. **`clinic_portal`**:
   - DOB: `DD/MM/YYYY` (6% day/month swap noise when both components <= 12)
   - Name: Patient-entered typos (12%), casual casing
   - Missing fields: ~15% missing phone, ~12% missing address, ~25% missing `member_id`

### Kickoff 5th Source (Phase 5)
5. **`telehealth_v5`**:
   - DOB: `YYYY/MM/DD`
   - Introduces `email` (kickoff schema extension)
   - Frequently omits `address_line` (35%) and `member_id` (30%), relies on `first_name`, `last_name`, `dob`, `phone`, and `email`

## 3. Noise & Edge Cases

- **Typos**: Single-character substitution, deletion, insertion, or adjacent transposition.
- **Swapped name parts**: `first_name` and `last_name` exchanged (primarily `claims_payer` and `clinic_portal`).
- **Nicknames**: Curated 25+ canonical name clusters (e.g., `William` <-> `Bill`/`Will`/`Billy`, `Elizabeth` <-> `Liz`/`Beth`/`Betty`, `Robert` <-> `Bob`/`Rob`, etc.).
- **Old addresses**: ~15% of entities have a prior address recorded in some sources.
- **Swapped DOB day/month**: Applied when day <= 12 and month <= 12 and day != month.
- **Partial member numbers**: Full `MEM-12345678` vs last 4–5 digits (`5678`, `****5678`).

## 4. Lookalikes (Twins & Family Households)

- **Twins (~4% of entities)**: Two distinct `entity_id`s sharing identical `last_name`, identical `dob`, identical `address_line`, `city`, `postal_code`, and frequently identical `phone`, but distinct `first_name` (and often distinct `middle_name`/`gender`).
- **Family members at same address (~4% of entities)**: Distinct `entity_id`s sharing `last_name`, `address_line`, `city`, `postal_code`, and `phone`, with distinct `dob` and `first_name`.

Matching rules and the pairwise classifier MUST keep lookalikes in separate entities while still merging genuine nickname/typo/stale-address variants of the same person.
