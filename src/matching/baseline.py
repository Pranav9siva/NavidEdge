"""Level 1 rule-based matching baseline."""

from __future__ import annotations

from typing import Any

from src.matching.features import compute_pair_features


def rule_score_pair(feats: dict[str, float]) -> float:
    """Compute deterministic rule-based match score in [0.0, 1.0]."""
    # Strong identifiers override minor noise unless hard conflict
    if feats["member_full_match"] == 1.0 and feats["dob_exact"] == 1.0 and feats["twin_risk_flag"] == 0.0:
        return 0.98
    if feats["email_match"] == 1.0 and feats["last_jw"] >= 0.80 and feats["twin_risk_flag"] == 0.0:
        return 0.95

    name_score = max(
        0.5 * feats["first_canon_jw"] + 0.5 * feats["last_jw"],
        feats["swapped_name_jw"] * 0.95,
    )
    dob_score = 1.0 if feats["dob_exact"] == 1.0 else (0.85 if feats["dob_swapped_dm"] == 1.0 else 0.0)

    score = (
        0.38 * name_score
        + 0.28 * dob_score
        + 0.14 * feats["phone_match"]
        + 0.08 * feats["address_jw"]
        + 0.07 * feats["member_last4_match"]
        + 0.05 * feats["gender_match"]
    )

    if feats["middle_conflict"] == 1.0:
        score -= 0.14
    if feats["gender_conflict"] == 1.0:
        score -= 0.18
    if feats["member_full_conflict"] == 1.0:
        score -= 0.25
    if feats["twin_risk_flag"] == 1.0:
        score -= 0.40
    if feats["family_risk_flag"] == 1.0:
        score -= 0.35

    return max(0.0, min(1.0, round(score, 4)))


def score_pairs_baseline(
    norm_records: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
    threshold: float = 0.68,
) -> list[tuple[int, int, float, dict[str, float]]]:
    """Score candidate pairs with the Level 1 rule baseline."""
    results: list[tuple[int, int, float, dict[str, float]]] = []
    for i, j in pairs:
        feats = compute_pair_features(norm_records[i], norm_records[j])
        score = rule_score_pair(feats)
        results.append((i, j, score, feats))
    return results
