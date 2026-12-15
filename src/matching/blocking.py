"""Multi-pass blocking for patient records without all-vs-all comparison."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any


def blocking_keys(norm_rec: dict[str, Any]) -> list[tuple[str, str]]:
    """Generate deterministic blocking keys for a normalized record."""
    keys: list[tuple[str, str]] = []
    last_sdx = norm_rec.get("last_soundex", "")
    first_sdx = norm_rec.get("first_soundex", "")
    byear = norm_rec.get("birth_year")
    dob = norm_rec.get("dob_iso", "")
    first_init = (norm_rec.get("first_canonical") or norm_rec.get("first_norm") or "")[:1]
    phone = norm_rec.get("phone_norm", "")
    mem4 = norm_rec.get("member_last4", "")
    email = norm_rec.get("email_norm", "")

    if last_sdx and byear is not None:
        keys.append(("sdx_byear", f"{last_sdx}|{byear}"))
    if dob and first_init:
        keys.append(("dob_finit", f"{dob}|{first_init}"))
    if phone:
        keys.append(("phone", phone))
    if mem4 and byear is not None:
        keys.append(("mem4_byear", f"{mem4}|{byear}"))
    if first_sdx and byear is not None:
        keys.append(("fsdx_byear", f"{first_sdx}|{byear}"))
    if email:
        keys.append(("email", email))
    return keys


def generate_candidate_pairs(
    norm_records: list[dict[str, Any]],
    max_block_size: int = 80,
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """Generate unique (i, j) candidate index pairs across all blocking passes."""
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(norm_records):
        for bkey in blocking_keys(rec):
            buckets[bkey].append(idx)

    pairs: set[tuple[int, int]] = set()
    pass_hits: dict[str, int] = defaultdict(int)
    skipped_large_blocks = 0

    for (pass_name, _), idxs in buckets.items():
        n = len(idxs)
        if n < 2:
            continue
        if n > max_block_size:
            skipped_large_blocks += 1
            continue
        for i, j in combinations(idxs, 2):
            pair = (i, j) if i < j else (j, i)
            if pair not in pairs:
                pairs.add(pair)
                pass_hits[pass_name] += 1

    pass_hits["skipped_large_blocks"] = skipped_large_blocks
    return sorted(pairs), dict(pass_hits)


def compute_blocking_metrics(
    norm_records: list[dict[str, Any]],
    candidate_pairs: list[tuple[int, int]],
    truth_entity_by_record: dict[str, str],
) -> dict[str, Any]:
    """Compute reduction ratio and blocking recall against ground truth entities."""
    n = len(norm_records)
    total_possible = n * (n - 1) // 2

    entity_counts: dict[str, int] = defaultdict(int)
    for rec in norm_records:
        eid = truth_entity_by_record[rec["record_id"]]
        entity_counts[eid] += 1

    total_true_pairs = sum(c * (c - 1) // 2 for c in entity_counts.values() if c > 1)

    captured_true = 0
    for i, j in candidate_pairs:
        e1 = truth_entity_by_record[norm_records[i]["record_id"]]
        e2 = truth_entity_by_record[norm_records[j]["record_id"]]
        if e1 == e2:
            captured_true += 1

    reduction_ratio = 1.0 - (len(candidate_pairs) / total_possible) if total_possible > 0 else 1.0
    blocking_recall = (captured_true / total_true_pairs) if total_true_pairs > 0 else 1.0

    return {
        "num_records": n,
        "total_possible_pairs": total_possible,
        "candidate_pairs": len(candidate_pairs),
        "reduction_ratio": round(reduction_ratio, 6),
        "total_true_pairs": total_true_pairs,
        "captured_true_pairs": captured_true,
        "blocking_recall": round(blocking_recall, 4),
    }
