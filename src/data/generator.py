"""Seeded synthetic patient record generator with realistic multi-source noise and lookalikes."""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.matching.normalize import NICKNAME_CLUSTERS

FIRST_NAMES_M = [
    "William", "Robert", "Michael", "Christopher", "Richard", "Thomas", "Matthew",
    "Nicholas", "Alexander", "Joseph", "Daniel", "Andrew", "Jonathan", "Samuel",
    "Benjamin", "Stephen", "Anthony", "Charles", "James", "Edward", "David",
    "Theodore", "Liam", "Noah", "Ethan", "Lucas", "Mason", "Logan", "Jacob",
    "Oliver", "Henry", "Sebastian", "Jack", "Owen", "Gabriel", "Caleb", "Ryan",
    "Nathan", "Aaron", "Evan", "Isaac", "Julian", "Dylan", "Luke", "Connor",
]

FIRST_NAMES_F = [
    "Elizabeth", "Margaret", "Katherine", "Jennifer", "Patricia", "Alexandra",
    "Rebecca", "Samantha", "Stephanie", "Victoria", "Olivia", "Emma", "Sophia",
    "Isabella", "Mia", "Charlotte", "Amelia", "Harper", "Evelyn", "Abigail",
    "Emily", "Hannah", "Grace", "Chloe", "Natalie", "Zoe", "Lily", "Lauren",
    "Madison", "Rachel", "Sarah", "Claire", "Audrey", "Maya", "Leah", "Nora",
    "Savannah", "Brooklyn", "Lucy", "Anna", "Caroline", "Allison", "Julia",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
    "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
    "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
    "Carter", "Roberts", "Gomez", "Phillips", "Evans", "Turner", "Diaz", "Parker",
    "Cruz", "Edwards", "Collins", "Reyes", "Stewart", "Morris", "Morales", "Murphy",
    "Cook", "Rogers", "Gutierrez", "Ortiz", "Morgan", "Cooper", "Peterson", "Bailey",
    "Reed", "Kelly", "Howard", "Ramos", "Kim", "Cox", "Ward", "Richardson", "Watson",
    "Brooks", "Chavez", "Wood", "James", "Bennett", "Gray", "Mendoza", "Ruiz", "Hughes",
    "Price", "Alvarez", "Castillo", "Sanders", "Patel", "Myers", "Long", "Ross",
    "Foster", "Jimenez", "Powell", "Jenkins", "Perry", "Russell", "Sullivan", "Bell",
    "Coleman", "Butler", "Henderson", "Barnes", "Gonzales", "Fisher", "Vasquez",
]

MIDDLE_NAMES = [
    "Ann", "Marie", "Lee", "Lynn", "Grace", "Rose", "Mae", "Jane", "Louise",
    "James", "Allen", "Scott", "Paul", "Ray", "Thomas", "Edward", "Joseph", "Dean",
]

STREET_NAMES = [
    "Oak", "Maple", "Pine", "Cedar", "Elm", "Washington", "Lake", "Hill",
    "Park", "Main", "Highland", "Sunset", "Meadow", "Forest", "River", "Spring",
    "Chestnut", "Walnut", "Birch", "Willow", "Evergreen", "Sycamore", "Lincoln",
    "Madison", "Jefferson", "Franklin", "Adams", "Jackson", "Monroe", "Liberty",
]

STREET_TYPES = ["Street", "Avenue", "Road", "Drive", "Lane", "Boulevard", "Court", "Terrace"]

CITIES = [
    ("Springfield", "62704"),
    ("Oakwood", "45419"),
    ("Riverside", "92501"),
    ("Fairview", "07022"),
    ("Georgetown", "78626"),
    ("Madison", "53703"),
    ("Franklin", "37064"),
    ("Arlington", "22201"),
    ("Burlington", "05401"),
    ("Lexington", "40507"),
    ("Ashland", "97520"),
    ("Bristol", "06010"),
]

CORE_SOURCES = ["ehr_hospital", "claims_payer", "pharmacy_rx", "clinic_portal"]

RAW_RECORD_FIELDS = [
    "record_id",
    "source_system",
    "raw_name",
    "first_name",
    "middle_name",
    "last_name",
    "dob",
    "gender",
    "phone",
    "address_line",
    "city",
    "postal_code",
    "member_id",
    "record_date",
    "email",
]

GROUND_TRUTH_FIELDS = [
    "record_id",
    "entity_id",
    "is_twin",
    "is_family_lookalike",
    "noise_tags",
]


def _inject_typo(text: str, rng: random.Random) -> str:
    """Apply a realistic single-character typo to a string."""
    if len(text) < 3:
        return text
    op = rng.choice(["swap", "delete", "replace", "insert"])
    idx = rng.randint(1, len(text) - 2)
    if op == "swap":
        return text[:idx] + text[idx + 1] + text[idx] + text[idx + 2:]
    if op == "delete":
        return text[:idx] + text[idx + 1:]
    if op == "replace":
        ch = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return text[:idx] + ch + text[idx + 1:]
    ch = rng.choice("aeioulnrst")
    return text[:idx] + ch + text[idx:]


def _format_dob(dob: date, source: str, rng: random.Random, tags: list[str]) -> str:
    """Format DOB according to source conventions and optionally inject day/month swap."""
    d = dob
    if source == "clinic_portal" and d.month <= 12 and d.day <= 12 and d.month != d.day:
        if rng.random() < 0.06:
            d = date(d.year, d.day, d.month)
            tags.append("swapped_dob")
    if source == "ehr_hospital":
        return d.strftime("%Y-%m-%d")
    if source == "claims_payer":
        return d.strftime("%m/%d/%Y")
    if source == "pharmacy_rx":
        return d.strftime("%d-%b-%Y")
    if source == "clinic_portal":
        return d.strftime("%d/%m/%Y")
    if source == "telehealth_v5":
        return d.strftime("%Y/%m/%d") if rng.random() < 0.6 else d.strftime("%Y-%m-%d")
    return d.strftime("%Y-%m-%d")


def _format_record_date(rec_date: date, source: str, rng: random.Random) -> str:
    """Format source record date according to source-system conventions."""
    if source == "ehr_hospital":
        return rec_date.strftime("%Y-%m-%d")
    if source == "claims_payer":
        return rec_date.strftime("%m/%d/%Y")
    if source == "pharmacy_rx":
        return rec_date.strftime("%d-%b-%Y")
    if source == "clinic_portal":
        return rec_date.strftime("%d/%m/%Y")
    if source == "telehealth_v5":
        return rec_date.strftime("%Y/%m/%d") if rng.random() < 0.6 else rec_date.strftime("%Y-%m-%d")
    return rec_date.strftime("%Y-%m-%d")


def _format_phone(digits: str, source: str) -> str:
    if not digits:
        return ""
    if source == "ehr_hospital":
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    if source == "claims_payer":
        return digits
    if source in ("pharmacy_rx", "clinic_portal", "telehealth_v5"):
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    return digits


def _make_address(rng: random.Random) -> tuple[str, str, str]:
    num = rng.randint(100, 9999)
    st = rng.choice(STREET_NAMES)
    st_type = rng.choice(STREET_TYPES)
    city, zip_code = rng.choice(CITIES)
    apt = f" Apt {rng.randint(1, 40)}" if rng.random() < 0.15 else ""
    return f"{num} {st} {st_type}{apt}", city, zip_code


def _build_entities(num_entities: int, rng: random.Random) -> list[dict[str, Any]]:
    """Build base entities including twins (~4%) and family household lookalikes (~4%)."""
    entities: list[dict[str, Any]] = []
    start_date = date(1940, 1, 1)
    span_days = (date(2006, 12, 31) - start_date).days

    i = 0
    while i < num_entities:
        gender = rng.choice(["M", "F"])
        first = rng.choice(FIRST_NAMES_M if gender == "M" else FIRST_NAMES_F)
        middle = rng.choice(MIDDLE_NAMES)
        last = rng.choice(LAST_NAMES)
        dob = start_date + timedelta(days=rng.randint(0, span_days))
        phone = f"{rng.randint(201, 989)}{rng.randint(200, 999)}{rng.randint(1000, 9999)}"
        addr, city, zip_code = _make_address(rng)
        old_addr, old_city, old_zip = _make_address(rng) if rng.random() < 0.25 else (addr, city, zip_code)
        mem_num = f"MEM-{rng.randint(10000000, 99999999)}"
        email = f"{first.lower()}.{last.lower()}{dob.year % 100}@example.org"

        ent = {
            "entity_id": f"ENT_{i + 1:06d}",
            "first_name": first,
            "middle_name": middle,
            "last_name": last,
            "dob": dob,
            "gender": gender,
            "phone": phone,
            "address_line": addr,
            "city": city,
            "postal_code": zip_code,
            "old_address_line": old_addr,
            "old_city": old_city,
            "old_postal_code": old_zip,
            "member_id": mem_num,
            "email": email,
            "is_twin": False,
            "is_family_lookalike": False,
        }
        entities.append(ent)
        i += 1

        # Twin lookalike (~4% of entities -> 2% pairs)
        if i < num_entities and rng.random() < 0.022:
            ent["is_twin"] = True
            twin_gender = rng.choice(["M", "F"])
            pool = FIRST_NAMES_M if twin_gender == "M" else FIRST_NAMES_F
            twin_first = rng.choice([n for n in pool if n != first])
            twin_middle = rng.choice([m for m in MIDDLE_NAMES if m != middle])
            twin_mem = f"MEM-{rng.randint(10000000, 99999999)}"
            entities.append({
                "entity_id": f"ENT_{i + 1:06d}",
                "first_name": twin_first,
                "middle_name": twin_middle,
                "last_name": last,
                "dob": dob,
                "gender": twin_gender,
                "phone": phone if rng.random() < 0.8 else f"{rng.randint(201, 989)}{rng.randint(200, 999)}{rng.randint(1000, 9999)}",
                "address_line": addr,
                "city": city,
                "postal_code": zip_code,
                "old_address_line": addr,
                "old_city": city,
                "old_postal_code": zip_code,
                "member_id": twin_mem,
                "email": f"{twin_first.lower()}.{last.lower()}{dob.year % 100}@example.org",
                "is_twin": True,
                "is_family_lookalike": False,
            })
            i += 1
        # Family household lookalike (~4% of entities -> 2% pairs)
        elif i < num_entities and rng.random() < 0.022:
            ent["is_family_lookalike"] = True
            fam_gender = rng.choice(["M", "F"])
            pool = FIRST_NAMES_M if fam_gender == "M" else FIRST_NAMES_F
            fam_first = rng.choice([n for n in pool if n != first])
            # Different DOB by +/- 2 to 30 years
            delta_years = rng.choice([-25, -22, -4, -3, 3, 5, 24, 27])
            try:
                fam_dob = dob.replace(year=max(1935, min(2010, dob.year + delta_years)))
            except ValueError:
                fam_dob = dob + timedelta(days=365 * delta_years)
            fam_mem = f"MEM-{rng.randint(10000000, 99999999)}"
            entities.append({
                "entity_id": f"ENT_{i + 1:06d}",
                "first_name": fam_first,
                "middle_name": rng.choice(MIDDLE_NAMES),
                "last_name": last,
                "dob": fam_dob,
                "gender": fam_gender,
                "phone": phone,
                "address_line": addr,
                "city": city,
                "postal_code": zip_code,
                "old_address_line": addr,
                "old_city": city,
                "old_postal_code": zip_code,
                "member_id": fam_mem,
                "email": f"{fam_first.lower()}.{last.lower()}{fam_dob.year % 100}@example.org",
                "is_twin": False,
                "is_family_lookalike": True,
            })
            i += 1

    return entities


def render_record_for_entity(
    ent: dict[str, Any],
    record_id: str,
    source: str,
    rng: random.Random,
    include_email: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Create one noisy source record and its corresponding ground-truth metadata."""
    tags: list[str] = []
    first = ent["first_name"]
    middle = ent["middle_name"]
    last = ent["last_name"]

    # Nicknames
    canon = first.lower()
    if canon in NICKNAME_CLUSTERS and ((source == "pharmacy_rx" and rng.random() < 0.18) or rng.random() < 0.08):
        first = rng.choice(NICKNAME_CLUSTERS[canon]).capitalize()
        tags.append("nickname")

    # Typos
    typo_prob = 0.12 if source == "clinic_portal" else (0.06 if source == "pharmacy_rx" else 0.03)
    if rng.random() < typo_prob:
        if rng.random() < 0.5:
            first = _inject_typo(first, rng)
            tags.append("typo_first")
        else:
            last = _inject_typo(last, rng)
            tags.append("typo_last")

    # Swapped first/last
    if source in ("claims_payer", "clinic_portal") and rng.random() < 0.045:
        first, last = last, first
        tags.append("swapped_names")

    # Middle name omission / initial only
    if source == "pharmacy_rx" or rng.random() < 0.35:
        middle_out = ""
    elif rng.random() < 0.65:
        middle_out = middle[0]
    else:
        middle_out = middle

    # Casing & raw_name
    raw_name = ""
    if source == "claims_payer":
        first_out = first.upper()
        last_out = last.upper()
        raw_name = f"{last_out}, {first_out}"
    else:
        first_out = first
        last_out = last

    # DOB
    dob_out = _format_dob(ent["dob"], source, rng, tags)

    # Gender
    if source == "claims_payer":
        gender_out = "Male" if ent["gender"] == "M" else "Female"
    else:
        gender_out = ent["gender"]

    # Phone with missingness
    phone_miss = 0.15 if source == "clinic_portal" else 0.06
    if rng.random() < phone_miss:
        phone_out = ""
        tags.append("missing_phone")
    else:
        phone_out = _format_phone(ent["phone"], source)

    # Address (old address + missingness + abbreviations)
    addr_miss = 0.35 if source == "telehealth_v5" else (0.12 if source == "clinic_portal" else 0.04)
    if rng.random() < addr_miss:
        addr_out, city_out, zip_out = "", "", ""
        tags.append("missing_address")
    else:
        use_old = rng.random() < (0.18 if source == "pharmacy_rx" else 0.08)
        if use_old and ent["old_address_line"] != ent["address_line"]:
            addr_out = ent["old_address_line"]
            city_out = ent["old_city"]
            zip_out = ent["old_postal_code"]
            tags.append("old_address")
        else:
            addr_out = ent["address_line"]
            city_out = ent["city"]
            zip_out = ent["postal_code"]
        if source in ("clinic_portal", "pharmacy_rx") and rng.random() < 0.5:
            for full_w, abbr in [("Street", "St"), ("Avenue", "Ave"), ("Road", "Rd"), ("Drive", "Dr"), ("Boulevard", "Blvd")]:
                addr_out = addr_out.replace(f" {full_w}", f" {abbr}")

    # Member ID (partial vs full vs missing)
    mem_miss = 0.30 if source == "telehealth_v5" else (0.25 if source == "clinic_portal" else 0.05)
    if rng.random() < mem_miss:
        mem_out = ""
        tags.append("missing_member_id")
    elif source in ("claims_payer", "pharmacy_rx") and rng.random() < 0.65:
        mem_out = f"****{ent['member_id'][-4:]}"
        tags.append("partial_member_id")
    else:
        mem_out = ent["member_id"]

    # Email (kickoff 5th source or optional)
    email_out = ""
    if include_email or source == "telehealth_v5":
        if rng.random() < 0.88:
            email_out = ent["email"]

    # Record date in source-specific format (2024-01-01 to 2026-06-30)
    rec_date = date(2024, 1, 1) + timedelta(days=rng.randint(0, 910))
    rec_date_out = _format_record_date(rec_date, source, rng)

    record = {
        "record_id": record_id,
        "source_system": source,
        "raw_name": raw_name,
        "first_name": first_out,
        "middle_name": middle_out,
        "last_name": last_out,
        "dob": dob_out,
        "gender": gender_out,
        "phone": phone_out,
        "address_line": addr_out,
        "city": city_out,
        "postal_code": zip_out,
        "member_id": mem_out,
        "record_date": rec_date_out,
        "email": email_out,
    }
    truth = {
        "record_id": record_id,
        "entity_id": ent["entity_id"],
        "is_twin": int(ent["is_twin"]),
        "is_family_lookalike": int(ent["is_family_lookalike"]),
        "noise_tags": ";".join(tags),
    }
    return record, truth


def generate_dataset(
    num_entities: int = 85000,
    seed: int = 42,
    output_dir: Path | str = Path("data"),
) -> dict[str, Any]:
    """Generate ~200k records across 4 core sources + separate eval-only ground truth."""
    rng = random.Random(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entities = _build_entities(num_entities, rng)

    records_path = out_dir / "records.csv"
    truth_path = out_dir / "ground_truth.csv"
    sample_path = out_dir / "sample_5k.csv"

    total_records = 0
    source_counts = {s: 0 for s in CORE_SOURCES}

    with (
        records_path.open("w", newline="", encoding="utf-8") as rf,
        truth_path.open("w", newline="", encoding="utf-8") as tf,
        sample_path.open("w", newline="", encoding="utf-8") as sf,
    ):
        r_writer = csv.DictWriter(rf, fieldnames=RAW_RECORD_FIELDS)
        t_writer = csv.DictWriter(tf, fieldnames=GROUND_TRUTH_FIELDS)
        s_writer = csv.DictWriter(sf, fieldnames=RAW_RECORD_FIELDS)
        r_writer.writeheader()
        t_writer.writeheader()
        s_writer.writeheader()

        for ent in entities:
            # 1 to 4 records per entity (average ~2.35 -> ~200k records for 85k entities)
            n_recs = rng.choices([1, 2, 3, 4], weights=[0.20, 0.40, 0.25, 0.15], k=1)[0]
            chosen_sources = rng.choices(CORE_SOURCES, k=n_recs)
            for src in chosen_sources:
                total_records += 1
                rec_id = f"REC_{total_records:07d}"
                rec, truth = render_record_for_entity(ent, rec_id, src, rng, include_email=False)
                r_writer.writerow(rec)
                t_writer.writerow(truth)
                source_counts[src] += 1
                if total_records <= 5000:
                    s_writer.writerow(rec)

    return {
        "num_entities": len(entities),
        "total_records": total_records,
        "source_counts": source_counts,
        "records_path": str(records_path),
        "truth_path": str(truth_path),
        "sample_path": str(sample_path),
        "seed": seed,
    }


def generate_fifth_source_and_late_batch(
    num_existing_sample: int = 1000,
    num_new_entities: int = 500,
    seed: int = 999,
    start_record_idx: int = 300001,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Generate Kickoff Phase 5 records: 5th source (telehealth_v5) + late-arriving batch."""
    rng = random.Random(seed)
    # Reconstruct first N base entities deterministically from seed 42? Even better:
    # generate a fresh batch of mixed known/new entities when caller provides existing entities,
    # or generate standalone telehealth_v5 records for evaluation.
    entities = _build_entities(num_existing_sample + num_new_entities, rng)
    records: list[dict[str, str]] = []
    truths: list[dict[str, Any]] = []
    idx = start_record_idx

    for ent in entities[:num_existing_sample]:
        # Create an anchor record in ehr_hospital and a 5th source telehealth_v5 record
        for src in ("ehr_hospital", "telehealth_v5"):
            rec_id = f"REC_{idx:07d}"
            idx += 1
            rec, truth = render_record_for_entity(ent, rec_id, src, rng, include_email=(src == "telehealth_v5"))
            records.append(rec)
            truths.append(truth)

    for ent in entities[num_existing_sample:]:
        rec_id = f"REC_{idx:07d}"
        idx += 1
        rec, truth = render_record_for_entity(ent, rec_id, "telehealth_v5", rng, include_email=True)
        records.append(rec)
        truths.append(truth)

    return records, truths
