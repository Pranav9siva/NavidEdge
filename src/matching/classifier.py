"""Level 2 pairwise ML classifier training, threshold tuning on dev, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.matching.blocking import generate_candidate_pairs
from src.matching.evaluate import compute_pairwise_metrics
from src.matching.features import FEATURE_NAMES, extract_feature_matrix
from src.matching.grouping import cluster_records


def train_pairwise_classifier(
    train_norm_records: list[dict[str, Any]],
    train_truth_by_id: dict[str, str],
    dev_norm_records: list[dict[str, Any]],
    dev_truth_by_id: dict[str, str],
    model_version: str = "v2.0.0-gbdt",
    random_state: int = 42,
    max_train_records: int | None = 50000,
) -> dict[str, Any]:
    """Train HistGradientBoostingClassifier on train pairs and tune threshold on dev."""
    train_slice = train_norm_records[:max_train_records] if max_train_records else train_norm_records
    train_pairs, _ = generate_candidate_pairs(train_slice)
    X_train, _ = extract_feature_matrix(train_slice, train_pairs)
    y_train = np.array(
        [
            1
            if train_truth_by_id[train_slice[i]["record_id"]]
            == train_truth_by_id[train_slice[j]["record_id"]]
            else 0
            for i, j in train_pairs
        ],
        dtype=np.int32,
    )

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=6,
        learning_rate=0.08,
        min_samples_leaf=20,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    # Pre-score dev candidate pairs ONCE to sweep threshold efficiently
    dev_pairs, dev_pass_hits = generate_candidate_pairs(dev_norm_records)
    X_dev, dev_feat_dicts = extract_feature_matrix(dev_norm_records, dev_pairs)
    dev_probs = clf.predict_proba(X_dev)[:, 1]

    scored_dev = [
        (i, j, float(prob), fdict)
        for (i, j), prob, fdict in zip(dev_pairs, dev_probs, dev_feat_dicts)
    ]

    best_threshold = 0.70
    best_f1 = -1.0
    threshold_sweep: list[dict[str, float]] = []

    for th in (0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85):
        pred_map, _ = cluster_records(
            dev_norm_records,
            scored_dev,
            match_threshold=th,
            review_low=max(0.35, th - 0.25),
            entity_prefix="DEV_ENT_",
        )
        metrics = compute_pairwise_metrics(pred_map, dev_truth_by_id)
        threshold_sweep.append({
            "threshold": th,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
        })
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = th

    return {
        "model": clf,
        "model_version": model_version,
        "feature_names": list(FEATURE_NAMES),
        "threshold": best_threshold,
        "review_low": round(max(0.35, best_threshold - 0.25), 2),
        "train_pairs": len(train_pairs),
        "train_positives": int(y_train.sum()),
        "dev_pass_hits": dev_pass_hits,
        "threshold_sweep": threshold_sweep,
    }


def score_pairs_classifier(
    model_bundle: dict[str, Any],
    norm_records: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int, float, dict[str, float]]]:
    """Score candidate pairs with a trained classifier bundle."""
    if not pairs:
        return []
    X, feat_dicts = extract_feature_matrix(norm_records, pairs)
    probs = model_bundle["model"].predict_proba(X)[:, 1]
    return [
        (i, j, float(prob), fdict)
        for (i, j), prob, fdict in zip(pairs, probs, feat_dicts)
    ]


def save_model_bundle(bundle: dict[str, Any], path: Path | str) -> Path:
    """Persist trained classifier bundle to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p)
    return p


def load_model_bundle(path: Path | str) -> dict[str, Any]:
    """Load persisted classifier bundle from disk."""
    return joblib.load(Path(path))
