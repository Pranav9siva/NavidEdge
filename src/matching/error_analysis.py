"""Error analysis breakdown: false merges (FP) and missed links (FN) by source & noise type."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any


def analyze_errors(
    raw_records: list[dict[str, Any]],
    pred_entity_by_record: dict[str, str],
    truth_rows: dict[str, dict[str, Any]],
    max_examples: int = 10,
) -> dict[str, Any]:
    """Analyze false merges and missed links across predicted vs true clusters."""
    rec_by_id = {r["record_id"]: r for r in raw_records}

    # Group records by predicted entity and by true entity
    pred_groups: dict[str, list[str]] = defaultdict(list)
    true_groups: dict[str, list[str]] = defaultdict(list)
    for rid, t_row in truth_rows.items():
        if rid in pred_entity_by_record:
            pred_groups[pred_entity_by_record[rid]].append(rid)
            true_groups[t_row["entity_id"]].append(rid)

    fp_breakdown: Counter[str] = Counter()
    fp_examples: list[dict[str, Any]] = []
    for p_ent, rids in pred_groups.items():
        if len(rids) < 2:
            continue
        for r1, r2 in combinations(rids, 2):
            t1, t2 = truth_rows[r1], truth_rows[r2]
            if t1["entity_id"] != t2["entity_id"]:
                if int(t1.get("is_twin", 0)) and int(t2.get("is_twin", 0)):
                    fp_breakdown["twin_false_merge"] += 1
                elif int(t1.get("is_family_lookalike", 0)) and int(t2.get("is_family_lookalike", 0)):
                    fp_breakdown["family_false_merge"] += 1
                else:
                    fp_breakdown["unrelated_collision"] += 1
                if len(fp_examples) < max_examples:
                    fp_examples.append({
                        "record_1": r1,
                        "record_2": r2,
                        "src_1": rec_by_id[r1]["source_system"],
                        "src_2": rec_by_id[r2]["source_system"],
                        "reason_category": (
                            "twin" if int(t1.get("is_twin", 0)) and int(t2.get("is_twin", 0))
                            else "family" if int(t1.get("is_family_lookalike", 0)) and int(t2.get("is_family_lookalike", 0))
                            else "collision"
                        ),
                    })

    fn_by_source_pair: Counter[str] = Counter()
    fn_by_noise_tag: Counter[str] = Counter()
    fn_examples: list[dict[str, Any]] = []
    for t_ent, rids in true_groups.items():
        if len(rids) < 2:
            continue
        for r1, r2 in combinations(rids, 2):
            if pred_entity_by_record[r1] != pred_entity_by_record[r2]:
                s1, s2 = sorted([rec_by_id[r1]["source_system"], rec_by_id[r2]["source_system"]])
                fn_by_source_pair[f"{s1}<->{s2}"] += 1
                tags = set(filter(None, (truth_rows[r1].get("noise_tags", "") + ";" + truth_rows[r2].get("noise_tags", "")).split(";")))
                if not tags:
                    fn_by_noise_tag["clean_or_other"] += 1
                else:
                    for tag in tags:
                        fn_by_noise_tag[tag] += 1
                if len(fn_examples) < max_examples:
                    fn_examples.append({
                        "record_1": r1,
                        "record_2": r2,
                        "sources": f"{s1}<->{s2}",
                        "noise_tags": sorted(tags),
                    })

    return {
        "false_merge_breakdown": dict(fp_breakdown.most_common()),
        "missed_link_by_source_pair": dict(fn_by_source_pair.most_common()),
        "missed_link_by_noise_tag": dict(fn_by_noise_tag.most_common()),
        "false_merge_examples": fp_examples,
        "missed_link_examples": fn_examples,
    }
