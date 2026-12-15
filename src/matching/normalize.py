"""Deterministic normalization utilities for patient records across all 5 sources."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

# Bidirectional canonical nickname map: variant -> canonical root
NICKNAME_CLUSTERS: dict[str, tuple[str, ...]] = {
    "william": ("bill", "billy", "will", "willy", "liam"),
    "robert": ("bob", "bobby", "rob", "robbie"),
    "elizabeth": ("liz", "lizzie", "beth", "betty", "eliza"),
    "margaret": ("maggie", "meg", "peggy", "marge"),
    "katherine": ("kate", "katie", "kathy", "kat", "catherine", "cathy"),
    "michael": ("mike", "mikey", "mick"),
    "christopher": ("chris", "topher"),
    "jennifer": ("jen", "jenny"),
    "richard": ("rick", "ricky", "rich", "dick"),
    "thomas": ("tom", "tommy"),
    "matthew": ("matt", "matty"),
    "nicholas": ("nick", "nicky"),
    "patricia": ("pat", "patty", "trish", "tricia"),
    "alexandra": ("alex", "lexi"),
    "alexander": ("alex", "xander"),
    "joseph": ("joe", "joey"),
    "daniel": ("dan", "danny"),
    "andrew": ("andy", "drew"),
    "rebecca": ("becca", "becky"),
    "jonathan": ("jon", "jonny"),
    "samantha": ("sam", "sammy"),
    "samuel": ("sam", "sammy"),
    "benjamin": ("ben", "benny"),
    "stephanie": ("steph", "stevie"),
    "stephen": ("steve", "steven"),
    "victoria": ("vicki", "vicky", "tori"),
    "anthony": ("tony",),
    "charles": ("charlie", "chuck"),
    "james": ("jim", "jimmy", "jamie"),
    "edward": ("ed", "eddie", "ted", "teddy"),
    "david": ("dave", "davey"),
    "theodore": ("theo", "ted", "teddy"),
}

NICKNAME_TO_CANONICAL: dict[str, str] = {}
for _canon, _variants in NICKNAME_CLUSTERS.items():
    NICKNAME_TO_CANONICAL[_canon] = _canon
    for _v in _variants:
        # Keep first mapping deterministically if shared (e.g. alex)
        NICKNAME_TO_CANONICAL.setdefault(_v, _canon)

STREET_ABBREVS = {
    "street": "st",
    "st.": "st",
    "avenue": "ave",
    "ave.": "ave",
    "boulevard": "blvd",
    "blvd.": "blvd",
    "road": "rd",
    "rd.": "rd",
    "drive": "dr",
    "dr.": "dr",
    "lane": "ln",
    "ln.": "ln",
    "court": "ct",
    "ct.": "ct",
    "terrace": "ter",
    "ter.": "ter",
    "place": "pl",
    "pl.": "pl",
    "apartment": "apt",
    "apt.": "apt",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
}

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_NON_ALPHA_RE = re.compile(r"[^a-z]")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_DIGIT_RE = re.compile(r"\D+")


def clean_text(value: Any) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if text in ("", "none", "nan", "null", "na", "n/a"):
        return ""
    text = _NON_ALNUM_SPACE_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def normalize_name_token(value: Any) -> str:
    """Normalize a single name string to lowercase alphabetic characters."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if text in ("", "none", "nan", "null", "na", "n/a"):
        return ""
    return _NON_ALPHA_RE.sub("", text)


def canonical_first_name(first_name: str) -> str:
    """Map known nicknames to their canonical root."""
    norm = normalize_name_token(first_name)
    return NICKNAME_TO_CANONICAL.get(norm, norm)


def soundex(name: str) -> str:
    """Compute standard 4-character American Soundex code for phonetic blocking."""
    clean = normalize_name_token(name)
    if not clean:
        return ""
    first_letter = clean[0].upper()
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    encoded: list[str] = []
    prev_code = mapping.get(clean[0], "")
    for ch in clean[1:]:
        code = mapping.get(ch, "")
        if code and code != prev_code:
            encoded.append(code)
        if ch not in ("h", "w"):
            prev_code = code
        if len(encoded) == 3:
            break
    return (first_letter + "".join(encoded) + "000")[:4]


def normalize_dob(raw_dob: Any, source_system: str = "") -> str:
    """Parse source-specific DOB strings into ISO YYYY-MM-DD (or empty string)."""
    if raw_dob is None:
        return ""
    s = str(raw_dob).strip()
    if not s or s.lower() in ("none", "nan", "null", "na"):
        return ""

    # Fast ISO check YYYY-MM-DD
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            dt = datetime.strptime(s, "%Y-%m-%d")
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # Source-guided formats first to disambiguate MM/DD/YYYY vs DD/MM/YYYY
    src = (source_system or "").lower()
    if src == "claims_payer":
        fmts = ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y")
    elif src == "clinic_portal":
        fmts = ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d")
    elif src == "pharmacy_rx":
        fmts = ("%d-%b-%Y", "%Y-%m-%d", "%m/%d/%Y")
    elif src == "telehealth_v5":
        fmts = ("%Y/%m/%d", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y")
    else:
        fmts = ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%d-%b-%Y", "%Y/%m/%d")

    for fmt in fmts:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    # Fallback for DD-MMM-YYYY with case variations
    m = re.match(r"^(\d{1,2})[-/\s]([A-Za-z]{3})[-/\s](\d{4})$", s)
    if m:
        day, mon_str, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mon = MONTH_MAP.get(mon_str)
        if mon:
            try:
                return datetime(year, mon, day).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return ""


def normalize_gender(raw_gender: Any) -> str:
    """Normalize gender to 'M', 'F', or 'U'."""
    if raw_gender is None:
        return "U"
    g = str(raw_gender).strip().lower()
    if g in ("m", "male", "man"):
        return "M"
    if g in ("f", "female", "woman"):
        return "F"
    return "U"


def normalize_phone(raw_phone: Any) -> str:
    """Extract 10-digit normalized US phone number (strips leading country code '1')."""
    if raw_phone is None:
        return ""
    digits = _NON_DIGIT_RE.sub("", str(raw_phone))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) == 10:
        return digits
    return digits if len(digits) >= 7 else ""


def normalize_address(raw_addr: Any) -> str:
    """Normalize street address with canonical street type abbreviations."""
    cleaned = clean_text(raw_addr)
    if not cleaned:
        return ""
    tokens = [STREET_ABBREVS.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)


def normalize_postal_code(raw_zip: Any) -> str:
    """Normalize postal code to 5-digit string."""
    if raw_zip is None:
        return ""
    digits = _NON_DIGIT_RE.sub("", str(raw_zip))
    return digits[:5] if len(digits) >= 5 else ""


def normalize_member_id(raw_member: Any) -> tuple[str, str]:
    """Return (full_alnum_member_id, last4_digits)."""
    if raw_member is None:
        return "", ""
    s = str(raw_member).strip().upper()
    if not s or s in ("NONE", "NAN", "NULL", "NA"):
        return "", ""
    alnum = re.sub(r"[^A-Z0-9]", "", s)
    digits = _NON_DIGIT_RE.sub("", s)
    last4 = digits[-4:] if len(digits) >= 4 else ""
    full = alnum if not s.startswith("*") and len(alnum) >= 6 else ""
    return full, last4


def normalize_email(raw_email: Any) -> str:
    """Normalize email address for 5th source & kickoff extension."""
    if raw_email is None:
        return ""
    s = str(raw_email).strip().lower()
    if not s or s in ("none", "nan", "null", "na") or "@" not in s:
        return ""
    return s


def extract_names(record: dict[str, Any]) -> tuple[str, str, str]:
    """Extract (first_name, middle_name, last_name) handling 'LAST, FIRST' raw_name."""
    first = normalize_name_token(record.get("first_name"))
    middle = normalize_name_token(record.get("middle_name"))
    last = normalize_name_token(record.get("last_name"))
    if (not first or not last) and record.get("raw_name"):
        raw = str(record["raw_name"]).strip()
        if "," in raw:
            parts = [p.strip() for p in raw.split(",", 1)]
            last = last or normalize_name_token(parts[0])
            rest = parts[1].split()
            if rest:
                first = first or normalize_name_token(rest[0])
                if len(rest) > 1 and not middle:
                    middle = normalize_name_token(rest[1])
        else:
            parts = raw.split()
            if len(parts) >= 2:
                first = first or normalize_name_token(parts[0])
                last = last or normalize_name_token(parts[-1])
    return first, middle, last


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return normalized representation of a raw patient record across all 5 sources."""
    src = str(record.get("source_system") or "").strip().lower()
    first, middle, last = extract_names(record)
    canon_first = canonical_first_name(first)
    dob_iso = normalize_dob(record.get("dob"), src)
    record_date_iso = normalize_dob(record.get("record_date"), src)
    birth_year = int(dob_iso[:4]) if len(dob_iso) >= 4 and dob_iso[:4].isdigit() else None
    member_full, member_last4 = normalize_member_id(record.get("member_id"))

    return {
        "record_id": str(record.get("record_id", "")),
        "source_system": src,
        "first_norm": first,
        "first_canonical": canon_first,
        "middle_initial": middle[:1] if middle else "",
        "last_norm": last,
        "last_soundex": soundex(last),
        "first_soundex": soundex(canon_first or first),
        "dob_iso": dob_iso,
        "record_date_iso": record_date_iso,
        "birth_year": birth_year,
        "gender_norm": normalize_gender(record.get("gender")),
        "phone_norm": normalize_phone(record.get("phone")),
        "address_norm": normalize_address(record.get("address_line")),
        "city_norm": clean_text(record.get("city")),
        "postal_norm": normalize_postal_code(record.get("postal_code")),
        "member_full": member_full,
        "member_last4": member_last4,
        "email_norm": normalize_email(record.get("email")),
    }
