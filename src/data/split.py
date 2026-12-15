"""Seeded entity-disjoint dataset splitter for train / dev / sealed_test.

IMPORTANT: Commit this script and SPLIT_SEED before any model training or tuning.
The sealed_test split (~20% of entities, ~40k records at 200k total) must only be
evaluated ONCE after modeling and threshold selection are finalized.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

from src.data.generator import GROUND_TRUTH_FIELDS, RAW_RECORD_FIELDS


def assign_split(entity_id: str, seed: int = 20261215) -> str:
    """Deterministic hash-based entity-disjoint split: 70% train, 10% dev, 20% sealed_test."""
    digest = hashlib.sha256(f"{seed}:{entity_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 10:
        return "dev"
    if bucket < 30:
        return "sealed_test"
    return "train"


def split_dataset(
    data_dir: Path | str = Path("data"),
    seed: int = 20261215,
) -> dict[str, Any]:
    """Split records.csv and ground_truth.csv into train, dev, and sealed_test files."""
    d = Path(data_dir)
    records_path = d / "records.csv"
    truth_path = d / "ground_truth.csv"

    if not records_path.exists() or not truth_path.exists():
        raise FileNotFoundError(f"Expected {records_path} and {truth_path} to exist before splitting.")

    writers: dict[str, tuple[Any, Any, Any, Any]] = {}
    counts = {"train": 0, "dev": 0, "sealed_test": 0}
    entity_sets: dict[str, set[str]] = {"train": set(), "dev": set(), "sealed_test": set()}

    try:
        for split_name in ("train", "dev", "sealed_test"):
            rf = (d / f"{split_name}_records.csv").open("w", newline="", encoding="utf-8")
            tf = (d / f"{split_name}_truth.csv").open("w", newline="", encoding="utf-8")
            rw = csv.DictWriter(rf, fieldnames=RAW_RECORD_FIELDS)
            tw = csv.DictWriter(tf, fieldnames=GROUND_TRUTH_FIELDS)
            rw.writeheader()
            tw.writeheader()
            writers[split_name] = (rf, tf, rw, tw)

        with (
            records_path.open("r", newline="", encoding="utf-8") as rf_in,
            truth_path.open("r", newline="", encoding="utf-8") as tf_in,
        ):
            r_reader = csv.DictReader(rf_in)
            t_reader = csv.DictReader(tf_in)
            for rec_row, truth_row in zip(r_reader, t_reader):
                if rec_row["record_id"] != truth_row["record_id"]:
                    raise ValueError(
                        f"Record/truth mismatch: {rec_row['record_id']} != {truth_row['record_id']}"
                    )
                ent_id = truth_row["entity_id"]
                split_name = assign_split(ent_id, seed=seed)
                _, _, rw, tw = writers[split_name]
                rw.writerow(rec_row)
                tw.writerow(truth_row)
                counts[split_name] += 1
                entity_sets[split_name].add(ent_id)
    finally:
        for rf, tf, _, _ in writers.values():
            rf.close()
            tf.close()

    return {
        "seed": seed,
        "record_counts": counts,
        "entity_counts": {k: len(v) for k, v in entity_sets.items()},
    }
