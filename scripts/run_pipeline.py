"""One-command end-to-end pipeline: generate -> split -> load & benchmark DB -> train -> dev eval -> kickoff -> sealed eval."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from scripts.run_sealed_eval import run_sealed_evaluation
from src.config import settings
from src.data.generator import generate_dataset, generate_fifth_source_and_late_batch
from src.data.split import split_dataset
from src.db.benchmark_queries import benchmark_indexes
from src.db.database import apply_kickoff_migration, apply_schema, db_session
from src.db.loader import (
    fetch_blocking_candidates,
    insert_records,
    load_csv_split,
    save_review_queue_items,
    upsert_entities_and_links,
)
from src.matching.baseline import score_pairs_baseline
from src.matching.blocking import compute_blocking_metrics, generate_candidate_pairs
from src.matching.classifier import (
    save_model_bundle,
    score_pairs_classifier,
    train_pairwise_classifier,
)
from src.matching.error_analysis import analyze_errors
from src.matching.evaluate import compute_pairwise_metrics, load_entity_map_csv
from src.matching.grouping import (
    cluster_records,
    connected_components_naive,
    link_incremental_record,
)
from src.matching.normalize import normalize_record


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_all(num_entities: int = settings.num_entities, skip_sealed: bool = False) -> dict[str, Any]:
    t_start = time.perf_counter()
    data_dir = settings.data_dir
    artifacts_dir = settings.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Generating synthetic dataset (num_entities={num_entities}, seed={settings.data_seed})...")
    gen_info = generate_dataset(num_entities=num_entities, seed=settings.data_seed, output_dir=data_dir)
    print(f"      Generated {gen_info['total_records']} records across {gen_info['num_entities']} entities.")

    print(f"[2/7] Splitting into train / dev / sealed_test (seed={settings.split_seed})...")
    split_info = split_dataset(data_dir=data_dir, seed=settings.split_seed)
    print(f"      Record counts: {split_info['record_counts']}")

    print("[3/7] Loading database & running before/after EXPLAIN QUERY PLAN index benchmarks...")
    if settings.sqlite_path.exists():
        settings.sqlite_path.unlink()
    with db_session(settings.sqlite_path) as conn:
        apply_schema(conn)
        for s_name in ("train", "dev", "sealed_test"):
            load_csv_split(conn, data_dir / f"{s_name}_records.csv", split_name=s_name)
        index_report = benchmark_indexes(conn, out_path=artifacts_dir / "index_benchmark.json")
    print(f"      Indexed {index_report['row_count']} rows in {index_report['index_build_ms']} ms.")

    print("[4/7] Evaluating blocking & Level 1 rule-based baseline on dev...")
    dev_raw = _read_csv(data_dir / "dev_records.csv")
    dev_norm = [normalize_record(r) for r in dev_raw]
    dev_truth_rows = {r["record_id"]: r for r in _read_csv(data_dir / "dev_truth.csv")}
    dev_truth_map = {rid: row["entity_id"] for rid, row in dev_truth_rows.items()}

    dev_pairs, dev_pass_hits = generate_candidate_pairs(dev_norm)
    dev_blocking = compute_blocking_metrics(dev_norm, dev_pairs, dev_truth_map)

    baseline_scored = score_pairs_baseline(dev_norm, dev_pairs)
    baseline_pred, _ = cluster_records(dev_norm, baseline_scored, match_threshold=0.68, review_low=0.45)
    baseline_metrics = compute_pairwise_metrics(baseline_pred, dev_truth_map)
    print(f"      Blocking recall={dev_blocking['blocking_recall']} | Baseline F1={baseline_metrics['f1']}")

    print("[5/7] Training Level 2 pairwise GBDT classifier & comparing grouping strategies on dev...")
    train_raw = _read_csv(data_dir / "train_records.csv")
    train_norm = [normalize_record(r) for r in train_raw]
    train_truth_map = load_entity_map_csv(data_dir / "train_truth.csv")

    bundle = train_pairwise_classifier(
        train_norm_records=train_norm,
        train_truth_by_id=train_truth_map,
        dev_norm_records=dev_norm,
        dev_truth_by_id=dev_truth_map,
        model_version=settings.model_version,
    )
    save_model_bundle(bundle, settings.model_path)

    dev_clf_scored = score_pairs_classifier(bundle, dev_norm, dev_pairs)
    dev_clf_pred, dev_review_items = cluster_records(
        dev_norm,
        dev_clf_scored,
        match_threshold=float(bundle["threshold"]),
        review_low=float(bundle["review_low"]),
        entity_prefix="DEV_ENT_",
    )
    dev_clf_metrics = compute_pairwise_metrics(dev_clf_pred, dev_truth_map)

    naive_cc_pred = connected_components_naive(
        dev_norm, dev_clf_scored, match_threshold=float(bundle["threshold"])
    )
    naive_cc_metrics = compute_pairwise_metrics(naive_cc_pred, dev_truth_map)

    err_report = analyze_errors(dev_raw, dev_clf_pred, dev_truth_rows)
    (artifacts_dir / "dev_error_analysis.json").write_text(
        json.dumps(err_report, indent=2), encoding="utf-8"
    )
    print(
        f"      Dev Classifier (conflict-aware) P={dev_clf_metrics['precision']} "
        f"R={dev_clf_metrics['recall']} F1={dev_clf_metrics['f1']} "
        f"(vs naive CC F1={naive_cc_metrics['f1']}, FP={naive_cc_metrics['fp']} -> {dev_clf_metrics['fp']})"
    )

    # Persist dev entities, links, and review queue to DB for API serving
    with db_session(settings.sqlite_path) as conn:
        ent_meta: dict[str, tuple[str, str, str]] = {}
        for nr in dev_norm:
            eid = dev_clf_pred[nr["record_id"]]
            ent_meta.setdefault(eid, (eid, nr["first_canonical"], nr["last_norm"], nr["dob_iso"]))
        links = [
            (nr["record_id"], dev_clf_pred[nr["record_id"]], 1.0, bundle["model_version"], "dev_batch")
            for nr in dev_norm
        ]
        upsert_entities_and_links(conn, list(ent_meta.values()), links)
        rq_tuples = [
            (item["record_id_1"], item["record_id_2"], item["score"], item["reason"])
            for item in dev_review_items[:500]
        ]
        if rq_tuples:
            save_review_queue_items(conn, rq_tuples)

    print("[6/7] Applying Kickoff Phase 5 migration, evaluating 5th source (telehealth_v5), and testing incremental linking...")
    with db_session(settings.sqlite_path) as conn:
        apply_kickoff_migration(conn)

    fifth_raw, fifth_truth = generate_fifth_source_and_late_batch(
        num_existing_sample=800,
        num_new_entities=200,
        seed=999,
    )
    fifth_norm = [normalize_record(r) for r in fifth_raw]
    fifth_truth_map = {t["record_id"]: t["entity_id"] for t in fifth_truth}
    fifth_pairs, _ = generate_candidate_pairs(fifth_norm)
    fifth_scored = score_pairs_classifier(bundle, fifth_norm, fifth_pairs)
    fifth_pred, _ = cluster_records(
        fifth_norm,
        fifth_scored,
        match_threshold=float(bundle["threshold"]),
        review_low=float(bundle["review_low"]),
        entity_prefix="FIFTH_ENT_",
    )
    fifth_metrics = compute_pairwise_metrics(fifth_pred, fifth_truth_map)

    # Incremental linking check on 50 telehealth_v5 records paired with anchor records in DB
    anchor_recs = [r for r in fifth_raw if r["source_system"] == "ehr_hospital"][:50]
    late_recs = [r for r in fifth_raw if r["source_system"] == "telehealth_v5"][:50]
    inc_correct = 0
    with db_session(settings.sqlite_path) as conn:
        insert_records(conn, anchor_recs, split_name="kickoff_anchor")
        anchor_ents = []
        anchor_links = []
        for r in anchor_recs:
            nr = normalize_record(r)
            eid = fifth_truth_map[r["record_id"]]
            anchor_ents.append((eid, nr["first_canonical"], nr["last_norm"], nr["dob_iso"]))
            anchor_links.append((r["record_id"], eid, 1.0, bundle["model_version"], "anchor"))
        upsert_entities_and_links(conn, anchor_ents, anchor_links)

        for r in late_recs:
            nr = normalize_record(r)
            cands = fetch_blocking_candidates(conn, nr, limit=50)
            out = link_incremental_record(nr, cands, bundle)
            if out["matched_entity_id"] == fifth_truth_map[r["record_id"]]:
                inc_correct += 1

        # Re-run index benchmark after kickoff migration so Q5_email_lookup is also verified
        index_report = benchmark_indexes(conn, out_path=artifacts_dir / "index_benchmark.json")
    print(
        f"      5th-source eval F1={fifth_metrics['f1']} | Incremental attach accuracy={inc_correct}/{len(late_recs)}"
    )

    sealed_summary = None
    if not skip_sealed:
        print("[7/7] Running sealed test evaluation ONCE...")
        sealed_summary = run_sealed_evaluation()
        print(
            f"      Sealed Test P={sealed_summary['metrics']['precision']} "
            f"R={sealed_summary['metrics']['recall']} F1={sealed_summary['metrics']['f1']}"
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    full_summary = {
        "elapsed_seconds": elapsed,
        "generation": gen_info,
        "split": split_info,
        "index_benchmark": index_report,
        "dev_blocking": dev_blocking,
        "dev_pass_hits": dev_pass_hits,
        "dev_baseline_metrics": baseline_metrics,
        "dev_classifier_metrics": dev_clf_metrics,
        "dev_naive_cc_metrics": naive_cc_metrics,
        "dev_review_queue_count": len(dev_review_items),
        "threshold_sweep": bundle["threshold_sweep"],
        "kickoff_fifth_source_metrics": fifth_metrics,
        "kickoff_incremental_attach": {"correct": inc_correct, "total": len(late_recs)},
        "sealed_test": sealed_summary,
    }
    (artifacts_dir / "metrics_summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )
    print(f"Done in {elapsed}s. Summary saved to artifacts/metrics_summary.json")
    return full_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full Track E patient matching pipeline.")
    parser.add_argument("--num-entities", type=int, default=settings.num_entities)
    parser.add_argument("--skip-sealed", action="store_true")
    args = parser.parse_args()
    run_all(num_entities=args.num_entities, skip_sealed=args.skip_sealed)
