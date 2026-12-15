"""Single-run sealed test evaluation script.

Runs the trained classifier and conflict-aware clustering ONCE on data/sealed_test_records.csv,
writes predictions/sealed_test_predictions.csv, and evaluates against data/sealed_test_truth.csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.config import settings
from src.matching.blocking import compute_blocking_metrics, generate_candidate_pairs
from src.matching.classifier import load_model_bundle, score_pairs_classifier
from src.matching.evaluate import (
    compute_pairwise_metrics,
    load_entity_map_csv,
    save_predictions_csv,
)
from src.matching.grouping import cluster_records
from src.matching.normalize import normalize_record


def run_sealed_evaluation(
    data_dir: Path | str = settings.data_dir,
    model_path: Path | str = settings.model_path,
    predictions_path: Path | str = settings.predictions_dir / "sealed_test_predictions.csv",
) -> dict[str, Any]:
    """Run sealed test inference once and return final metrics."""
    d = Path(data_dir)
    bundle = load_model_bundle(model_path)

    with (d / "sealed_test_records.csv").open("r", newline="", encoding="utf-8") as fh:
        raw_records = list(csv.DictReader(fh))

    norm_records = [normalize_record(r) for r in raw_records]
    truth_map = load_entity_map_csv(d / "sealed_test_truth.csv")

    pairs, pass_hits = generate_candidate_pairs(norm_records)
    block_stats = compute_blocking_metrics(norm_records, pairs, truth_map)
    scored = score_pairs_classifier(bundle, norm_records, pairs)

    pred_map, review_items = cluster_records(
        norm_records,
        scored,
        match_threshold=float(bundle["threshold"]),
        review_low=float(bundle["review_low"]),
        entity_prefix="SEALED_ENT_",
    )
    save_predictions_csv(pred_map, predictions_path)
    metrics = compute_pairwise_metrics(pred_map, truth_map)

    return {
        "model_version": bundle["model_version"],
        "threshold": bundle["threshold"],
        "blocking": block_stats,
        "pass_hits": pass_hits,
        "metrics": metrics,
        "review_queue_count": len(review_items),
        "predictions_path": str(predictions_path),
    }


if __name__ == "__main__":
    summary = run_sealed_evaluation()
    print(json.dumps(summary, indent=2))
