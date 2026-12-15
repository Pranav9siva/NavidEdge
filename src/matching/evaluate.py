"""Pairwise precision, recall, and F1 evaluation from predicted entity IDs vs ground truth."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _comb2(n: int) -> int:
    return n * (n - 1) // 2


def compute_pairwise_metrics(
    pred_entity_by_record: dict[str, str],
    truth_entity_by_record: dict[str, str],
) -> dict[str, Any]:
    """Compute exact pairwise precision, recall, F1 in O(N) via contingency table."""
    common_ids = [rid for rid in truth_entity_by_record if rid in pred_entity_by_record]
    if not common_ids:
        raise ValueError("No overlapping record_ids between predictions and ground truth.")

    true_counts: Counter[str] = Counter()
    pred_counts: Counter[str] = Counter()
    joint_counts: Counter[tuple[str, str]] = Counter()

    for rid in common_ids:
        t_id = truth_entity_by_record[rid]
        p_id = pred_entity_by_record[rid]
        true_counts[t_id] += 1
        pred_counts[p_id] += 1
        joint_counts[(t_id, p_id)] += 1

    total_true_pairs = sum(_comb2(c) for c in true_counts.values())
    total_pred_pairs = sum(_comb2(c) for c in pred_counts.values())
    tp = sum(_comb2(c) for c in joint_counts.values())
    fp = total_pred_pairs - tp
    fn = total_true_pairs - tp

    precision = tp / total_pred_pairs if total_pred_pairs > 0 else 1.0
    recall = tp / total_true_pairs if total_true_pairs > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "num_records": len(common_ids),
        "true_entities": len(true_counts),
        "pred_entities": len(pred_counts),
        "true_pairs": total_true_pairs,
        "pred_pairs": total_pred_pairs,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def load_entity_map_csv(path: Path | str, id_col: str = "record_id", entity_col: str = "entity_id") -> dict[str, str]:
    """Load record_id -> entity_id mapping from a CSV file."""
    mapping: dict[str, str] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mapping[row[id_col]] = row[entity_col]
    return mapping


def save_predictions_csv(pred_entity_by_record: dict[str, str], path: Path | str) -> Path:
    """Save predictions in template format (record_id, predicted_entity_id)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["record_id", "predicted_entity_id"])
        for rid in sorted(pred_entity_by_record):
            writer.writerow([rid, pred_entity_by_record[rid]])
    return p
