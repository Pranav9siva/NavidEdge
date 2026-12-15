"""Pairwise similarity feature extraction including lookalike/twin conflict signals."""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_NAMES = [
    "first_jw",
    "first_canon_jw",
    "last_jw",
    "swapped_name_jw",
    "nickname_match",
    "last_soundex_match",
    "first_soundex_match",
    "middle_match",
    "middle_conflict",
    "dob_exact",
    "dob_swapped_dm",
    "dob_year_match",
    "dob_sim",
    "gender_match",
    "gender_conflict",
    "phone_match",
    "address_jw",
    "postal_match",
    "member_full_match",
    "member_full_conflict",
    "member_last4_match",
    "email_match",
    "twin_risk_flag",
    "family_risk_flag",
]


def jaro_winkler(s1: str, s2: str, prefix_scale: float = 0.1) -> float:
    """Compute Jaro-Winkler string similarity in [0.0, 1.0]."""
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0

    len1, len2 = len(s1), len(s2)
    match_dist = max(len1, len2) // 2 - 1
    if match_dist < 0:
        match_dist = 0

    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0

    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if not s2_matches[j] and s1[i] == s2[j]:
                s1_matches[i] = True
                s2_matches[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len1):
        if s1_matches[i]:
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                transpositions += 1
            k += 1

    jaro = (
        matches / len1
        + matches / len2
        + (matches - transpositions / 2.0) / matches
    ) / 3.0

    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break

    return jaro + prefix * prefix_scale * (1.0 - jaro)


def _dob_similarity(d1: str, d2: str) -> tuple[float, float, float, float]:
    """Return (dob_exact, dob_swapped_dm, dob_year_match, dob_char_sim)."""
    if not d1 or not d2:
        return 0.0, 0.0, 0.0, 0.0
    if d1 == d2:
        return 1.0, 0.0, 1.0, 1.0

    y1, m1, day1 = d1[:4], d1[5:7], d1[8:10]
    y2, m2, day2 = d2[:4], d2[5:7], d2[8:10]
    year_match = 1.0 if y1 == y2 else 0.0
    swapped_dm = 1.0 if (y1 == y2 and m1 == day2 and day1 == m2 and m1 != day1) else 0.0

    same_chars = sum(c1 == c2 for c1, c2 in zip(d1, d2))
    char_sim = same_chars / 10.0
    return 0.0, swapped_dm, year_match, char_sim


def compute_pair_features(r1: dict[str, Any], r2: dict[str, Any]) -> dict[str, float]:
    """Compute dictionary of pairwise similarity and conflict features."""
    f1, f2 = r1.get("first_norm", ""), r2.get("first_norm", "")
    fc1, fc2 = r1.get("first_canonical", ""), r2.get("first_canonical", "")
    l1, l2 = r1.get("last_norm", ""), r2.get("last_norm", "")
    m1, m2 = r1.get("middle_initial", ""), r2.get("middle_initial", "")

    first_jw = jaro_winkler(f1, f2)
    first_canon_jw = jaro_winkler(fc1, fc2)
    last_jw = jaro_winkler(l1, l2)
    swapped_name_jw = (jaro_winkler(f1, l2) + jaro_winkler(l1, f2)) / 2.0
    nickname_match = 1.0 if (fc1 and fc1 == fc2 and f1 != f2) else 0.0

    last_sdx_match = 1.0 if (r1.get("last_soundex") and r1.get("last_soundex") == r2.get("last_soundex")) else 0.0
    first_sdx_match = 1.0 if (r1.get("first_soundex") and r1.get("first_soundex") == r2.get("first_soundex")) else 0.0

    middle_match = 1.0 if (m1 and m2 and m1 == m2) else 0.0
    middle_conflict = 1.0 if (m1 and m2 and m1 != m2) else 0.0

    dob_exact, dob_swapped_dm, dob_year_match, dob_sim = _dob_similarity(
        r1.get("dob_iso", ""), r2.get("dob_iso", "")
    )

    g1, g2 = r1.get("gender_norm", "U"), r2.get("gender_norm", "U")
    gender_match = 1.0 if (g1 in ("M", "F") and g1 == g2) else 0.0
    gender_conflict = 1.0 if (g1 in ("M", "F") and g2 in ("M", "F") and g1 != g2) else 0.0

    p1, p2 = r1.get("phone_norm", ""), r2.get("phone_norm", "")
    phone_match = 1.0 if (p1 and p1 == p2) else 0.0

    a1, a2 = r1.get("address_norm", ""), r2.get("address_norm", "")
    addr_jw = jaro_winkler(a1, a2) if (a1 and a2) else 0.0
    z1, z2 = r1.get("postal_norm", ""), r2.get("postal_norm", "")
    postal_match = 1.0 if (z1 and z1 == z2) else 0.0

    mf1, mf2 = r1.get("member_full", ""), r2.get("member_full", "")
    member_full_match = 1.0 if (mf1 and mf1 == mf2) else 0.0
    member_full_conflict = 1.0 if (mf1 and mf2 and mf1 != mf2) else 0.0
    ml1, ml2 = r1.get("member_last4", ""), r2.get("member_last4", "")
    member_last4_match = 1.0 if (ml1 and ml1 == ml2) else 0.0

    e1, e2 = r1.get("email_norm", ""), r2.get("email_norm", "")
    email_match = 1.0 if (e1 and e1 == e2) else 0.0

    # Lookalike guardrails:
    # Twin risk: same DOB, same surname, shared address or phone, clearly distinct first names,
    # and not a swapped-name case
    shared_household = bool(phone_match or addr_jw >= 0.85)
    distinct_first = first_canon_jw < 0.72 and swapped_name_jw < 0.80 and nickname_match == 0.0
    twin_risk = 1.0 if (
        dob_exact == 1.0
        and last_jw >= 0.88
        and shared_household
        and distinct_first
        and member_full_match == 0.0
    ) else 0.0

    # Family household risk: same surname & household, different DOB (not swapped), distinct first name
    family_risk = 1.0 if (
        dob_exact == 0.0
        and dob_swapped_dm == 0.0
        and last_jw >= 0.88
        and shared_household
        and distinct_first
        and member_full_match == 0.0
    ) else 0.0

    return {
        "first_jw": first_jw,
        "first_canon_jw": first_canon_jw,
        "last_jw": last_jw,
        "swapped_name_jw": swapped_name_jw,
        "nickname_match": nickname_match,
        "last_soundex_match": last_sdx_match,
        "first_soundex_match": first_sdx_match,
        "middle_match": middle_match,
        "middle_conflict": middle_conflict,
        "dob_exact": dob_exact,
        "dob_swapped_dm": dob_swapped_dm,
        "dob_year_match": dob_year_match,
        "dob_sim": dob_sim,
        "gender_match": gender_match,
        "gender_conflict": gender_conflict,
        "phone_match": phone_match,
        "address_jw": addr_jw,
        "postal_match": postal_match,
        "member_full_match": member_full_match,
        "member_full_conflict": member_full_conflict,
        "member_last4_match": member_last4_match,
        "email_match": email_match,
        "twin_risk_flag": twin_risk,
        "family_risk_flag": family_risk,
    }


def extract_feature_matrix(
    norm_records: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Compute feature matrix (N_pairs, N_features) and feature dict list."""
    dicts: list[dict[str, float]] = []
    rows = np.zeros((len(pairs), len(FEATURE_NAMES)), dtype=np.float32)
    for row_idx, (i, j) in enumerate(pairs):
        fd = compute_pair_features(norm_records[i], norm_records[j])
        dicts.append(fd)
        rows[row_idx] = [fd[name] for name in FEATURE_NAMES]
    return rows, dicts
