"""Unit tests for seeded generation and entity-disjoint sealed split logic."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.data.generator import generate_dataset
from src.data.split import assign_split, split_dataset


class TestDataSplit(unittest.TestCase):
    def test_assign_split_is_deterministic(self) -> None:
        s1 = assign_split("ENT_000123", seed=20261215)
        s2 = assign_split("ENT_000123", seed=20261215)
        self.assertEqual(s1, s2)
        self.assertIn(s1, ("train", "dev", "sealed_test"))

    def test_entity_disjoint_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            generate_dataset(num_entities=300, seed=42, output_dir=tmp_path)
            split_info = split_dataset(data_dir=tmp_path, seed=20261215)

            self.assertGreater(split_info["record_counts"]["train"], 0)
            self.assertGreater(split_info["record_counts"]["dev"], 0)
            self.assertGreater(split_info["record_counts"]["sealed_test"], 0)

            split_entities: dict[str, set[str]] = {}
            for name in ("train", "dev", "sealed_test"):
                with (tmp_path / f"{name}_truth.csv").open("r", encoding="utf-8") as fh:
                    split_entities[name] = {r["entity_id"] for r in csv.DictReader(fh)}

            self.assertEqual(len(split_entities["train"] & split_entities["dev"]), 0)
            self.assertEqual(len(split_entities["train"] & split_entities["sealed_test"]), 0)
            self.assertEqual(len(split_entities["dev"] & split_entities["sealed_test"]), 0)


if __name__ == "__main__":
    unittest.main()
