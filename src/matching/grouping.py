"""Conflict-aware entity grouping, lookalike guardrails, review queue, and incremental linking."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.matching.features import compute_pair_features


def _has_hard_conflict(feats: dict[str, float]) -> str | None:
    """Return a conflict reason if two records must NOT be merged automatically."""
    if feats["twin_risk_flag"] == 1.0:
        return "possible_twin_conflict"
    if feats["family_risk_flag"] == 1.0:
        return "family_household_lookalike"
    if feats["member_full_conflict"] == 1.0:
        return "distinct_member_ids"
    if feats["gender_conflict"] == 1.0 and feats["member_full_match"] == 0.0 and feats["email_match"] == 0.0:
        return "gender_conflict"
    if feats["middle_conflict"] == 1.0 and feats["dob_exact"] == 1.0 and feats["first_canon_jw"] < 0.85:
        return "middle_initial_and_first_name_conflict"
    return None


def _explain_uncertainty(feats: dict[str, float], score: float) -> str:
    """Generate a concise human-readable reason for review-queue items."""
    conflict = _has_hard_conflict(feats)
    if conflict:
        return conflict
    if feats["dob_swapped_dm"] == 1.0:
        return "swapped_dob_day_month"
    if feats["nickname_match"] == 1.0 and feats["address_jw"] < 0.6:
        return "nickname_with_different_or_missing_address"
    if feats["address_jw"] < 0.5 and feats["phone_match"] == 0.0:
        return "stale_or_missing_contact_fields"
    if feats["swapped_name_jw"] > feats["first_canon_jw"]:
        return "possible_swapped_first_last_name"
    return f"uncertain_score_{score:.2f}"


def cluster_records(
    norm_records: list[dict[str, Any]],
    scored_pairs: list[tuple[int, int, float, dict[str, float]]],
    match_threshold: float = 0.72,
    review_low: float = 0.45,
    conflict_floor: float = 0.25,
    entity_prefix: str = "PRED_ENT_",
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Group scored pairs into conflict-free entities and emit review queue entries.

    Resolves transitive conflicts (A~B, B~C, but A not~C) by sorting high-confidence
    edges descending and blocking any cluster merge that bridges known conflicting pairs.
    """
    n = len(norm_records)
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    conflict_edges: set[tuple[int, int]] = set()
    positive_edges: list[tuple[float, int, int, dict[str, float]]] = []
    review_items: list[dict[str, Any]] = []
    seen_review: set[tuple[int, int]] = set()

    for i, j, score, feats in scored_pairs:
        a, b = (i, j) if i < j else (j, i)
        hard_conflict = _has_hard_conflict(feats)

        if hard_conflict is not None or score < conflict_floor:
            conflict_edges.add((a, b))
            # Twins / lookalikes with high superficial overlap go to review queue if borderline
            if hard_conflict in ("possible_twin_conflict", "family_household_lookalike") and score >= 0.25:
                if (a, b) not in seen_review:
                    seen_review.add((a, b))
                    review_items.append({
                        "record_id_1": norm_records[a]["record_id"],
                        "record_id_2": norm_records[b]["record_id"],
                        "score": round(score, 4),
                        "reason": hard_conflict,
                    })
            continue

        if score >= match_threshold:
            positive_edges.append((score, a, b, feats))
        elif score >= review_low:
            if (a, b) not in seen_review:
                seen_review.add((a, b))
                review_items.append({
                    "record_id_1": norm_records[a]["record_id"],
                    "record_id_2": norm_records[b]["record_id"],
                    "score": round(score, 4),
                    "reason": _explain_uncertainty(feats, score),
                })

    # Sort descending so strongest links form core clusters first
    positive_edges.sort(key=lambda item: item[0], reverse=True)

    for score, a, b, _feats in positive_edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue

        ca, cb = members[ra], members[rb]
        blocked = False
        for u in ca:
            for v in cb:
                p = (u, v) if u < v else (v, u)
                if p in conflict_edges:
                    blocked = True
                    break
                # Check implicit conflict for unblocked cross-cluster pairs in small clusters
                if len(ca) * len(cb) <= 16:
                    pair_feats = compute_pair_features(norm_records[u], norm_records[v])
                    if _has_hard_conflict(pair_feats) is not None:
                        conflict_edges.add(p)
                        blocked = True
                        break
            if blocked:
                break

        if blocked:
            pair_key = (a, b)
            if pair_key not in seen_review:
                seen_review.add(pair_key)
                review_items.append({
                    "record_id_1": norm_records[a]["record_id"],
                    "record_id_2": norm_records[b]["record_id"],
                    "score": round(score, 4),
                    "reason": "transitive_conflict_blocked",
                })
            continue

        # Union smaller cluster into larger
        if len(ca) < len(cb):
            ra, rb = rb, ra
            ca, cb = cb, ca
        parent[rb] = ra
        ca.extend(cb)
        del members[rb]

    # Assign deterministic entity IDs ordered by earliest record_id in each cluster
    clusters_sorted = sorted(
        members.values(),
        key=lambda idxs: min(norm_records[idx]["record_id"] for idx in idxs),
    )
    pred_entity_by_record: dict[str, str] = {}
    for ent_idx, idxs in enumerate(clusters_sorted, start=1):
        eid = f"{entity_prefix}{ent_idx:06d}"
        for idx in idxs:
            pred_entity_by_record[norm_records[idx]["record_id"]] = eid

    review_items.sort(key=lambda item: item["score"], reverse=True)
    return pred_entity_by_record, review_items


def link_incremental_record(
    norm_new: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    model_bundle: dict[str, Any],
    match_threshold: float | None = None,
    review_low: float | None = None,
) -> dict[str, Any]:
    """Score one incoming record against indexed DB candidates without rerunning batch clustering."""
    th = match_threshold if match_threshold is not None else float(model_bundle["threshold"])
    r_low = review_low if review_low is not None else float(model_bundle["review_low"])

    if not candidate_rows:
        return {
            "decision": "new_entity",
            "matched_entity_id": None,
            "best_score": 0.0,
            "matches": [],
            "review_items": [],
        }

    # Build lightweight normalized dicts from DB rows
    cand_norms: list[dict[str, Any]] = []
    for row in candidate_rows:
        cand_norms.append({
            "record_id": row["record_id"],
            "source_system": row["source_system"],
            "first_norm": row["first_norm"],
            "first_canonical": row["first_canonical"],
            "middle_initial": row["middle_initial"],
            "last_norm": row["last_norm"],
            "last_soundex": row["last_soundex"],
            "first_soundex": "",
            "dob_iso": row["dob_iso"],
            "birth_year": row["birth_year"],
            "gender_norm": row["gender_norm"],
            "phone_norm": row["phone_norm"],
            "address_norm": row["address_norm"],
            "city_norm": row["city_norm"],
            "postal_norm": row["postal_norm"],
            "member_full": row["member_full"],
            "member_last4": row["member_last4"],
            "email_norm": row.get("email_norm", ""),
        })

    import numpy as np
    from src.matching.features import FEATURE_NAMES

    feat_dicts = [compute_pair_features(norm_new, c) for c in cand_norms]
    X = np.array([[fd[name] for name in FEATURE_NAMES] for fd in feat_dicts], dtype=np.float32)
    probs = model_bundle["model"].predict_proba(X)[:, 1]

    matches: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    best_entity_id = None
    best_entity_score = 0.0

    for row, cand, prob, fd in zip(candidate_rows, cand_norms, probs, feat_dicts):
        score = float(prob)
        conflict = _has_hard_conflict(fd)
        ent_id = row.get("linked_entity_id")

        if conflict is None and score >= th:
            matches.append({
                "record_id": cand["record_id"],
                "entity_id": ent_id,
                "source_system": cand["source_system"],
                "score": round(score, 4),
                "conflict": None,
            })
            if ent_id and score > best_entity_score:
                best_entity_score = score
                best_entity_id = ent_id
        elif score >= r_low or (conflict in ("possible_twin_conflict", "family_household_lookalike") and score >= 0.25):
            reason = conflict or _explain_uncertainty(fd, score)
            review_items.append({
                "candidate_record_id": cand["record_id"],
                "entity_id": ent_id,
                "score": round(score, 4),
                "reason": reason,
            })

    matches.sort(key=lambda m: m["score"], reverse=True)
    review_items.sort(key=lambda r: r["score"], reverse=True)

    return {
        "decision": "attach_existing" if best_entity_id else "new_entity",
        "matched_entity_id": best_entity_id,
        "best_score": round(best_entity_score, 4),
        "matches": matches,
        "review_items": review_items,
    }


def connected_components_naive(
    norm_records: list[dict[str, Any]],
    scored_pairs: list[tuple[int, int, float, dict[str, float]]],
    match_threshold: float = 0.72,
    entity_prefix: str = "CC_ENT_",
) -> dict[str, str]:
    """Reference naive connected-components clustering (used for stretch comparison)."""
    import networkx as nx

    g = nx.Graph()
    for idx in range(len(norm_records)):
        g.add_node(idx)
    for i, j, score, _ in scored_pairs:
        if score >= match_threshold:
            g.add_edge(i, j, weight=score)

    pred: dict[str, str] = {}
    for ent_idx, comp in enumerate(nx.connected_components(g), start=1):
        eid = f"{entity_prefix}{ent_idx:06d}"
        for idx in comp:
            pred[norm_records[idx]["record_id"]] = eid
    return pred
