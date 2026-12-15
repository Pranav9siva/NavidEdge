# Evaluation & Error Analysis

All metrics below are measured directly from [`scripts/run_pipeline.py`](../scripts/run_pipeline.py) and saved in [`artifacts/metrics_summary.json`](../artifacts/metrics_summary.json) and [`artifacts/dev_error_analysis.json`](../artifacts/dev_error_analysis.json).

## 1. Blocking Performance

| Split | Records | Total Possible Pairs | Candidate Pairs | Reduction Ratio | True Pairs | Captured True Pairs | Blocking Recall |
|---|---|---|---|---|---|---|---|
| `dev` | 20,208 | 204,171,528 | 85,121 | **0.999583** | 17,666 | 17,638 | **0.9984** |
| `sealed_test` | 39,450 | 778,131,525 | 300,817 | **0.999613** | 34,137 | 34,087 | **0.9985** |

## 2. Matching Quality: Baseline vs. Classifier vs. Naive Clustering

| Method | Split | Precision | Recall | F1 | TP | FP (False Merges) | FN (Missed Links) |
|---|---|---|---|---|---|---|---|
| Level 1 Rule Baseline + Conflict-Aware | `dev` | 0.9997 | 0.9964 | 0.9980 | 17,602 | 6 | 64 |
| Level 2 GBDT + Naive Connected Components | `dev` | 0.9993 | 0.9988 | 0.9990 | 17,644 | **12** | 22 |
| **Level 2 GBDT + Conflict-Aware Clustering** | `dev` | **1.0000** | **0.9962** | **0.9981** | 17,599 | **0** | 67 |
| **Level 2 GBDT + Conflict-Aware Clustering** | `sealed_test` | **0.9999** | **0.9955** | **0.9977** | 33,982 | **2** | 155 |

### Threshold Tuning (Dev)
Threshold sweep across `0.50`–`0.85` peaked at `0.50`–`0.55` (`P=1.0, R=0.9962, F1=0.9981`), tapering slightly to `F1=0.9980` at `0.60+`. We selected `threshold=0.50` (with `review_low=0.35`), routing **54** borderline/lookalike pairs on `dev` and **135** pairs on `sealed_test` to `review_queue`.

### Kickoff Phase 5 Evaluation
- **5th source (`telehealth_v5`) cross-source batch (1,800 records, 1,000 entities)**: `Precision=1.0`, `Recall=1.0`, `F1=1.0` (0 FP, 0 FN).
- **Incremental late-batch attach accuracy**: **50 / 50** incoming `telehealth_v5` records correctly attached to their existing `ehr_hospital` entities in SQLite without rerunning full clustering.

## 3. Error Analysis Findings (`dev`)

- **False Merges (FP)**: **0** on `dev` (down from 6 in the rule baseline and 12 in naive connected components). Lookalike guards (`twin_risk_flag`, `family_risk_flag`, `distinct_member_ids`, and `transitive_conflict_blocked`) prevented twin and household merges as well as noisy transitive chains.
- **Missed Links (FN = 67 pairs on `dev`)**:
  - **By source pair**: Most missed links involve `clinic_portal` and `pharmacy_rx` (`clinic_portal<->pharmacy_rx`: 12, `clinic_portal<->clinic_portal`: 12, `claims_payer<->pharmacy_rx`: 11, `pharmacy_rx<->pharmacy_rx`: 10, `ehr_hospital<->pharmacy_rx`: 9).
  - **By compound noise tags**: Missed links almost always combine multiple simultaneous corruptions:
    - `partial_member_id` (34), `typo_first` (31), `missing_member_id` (30), `nickname` (29), `missing_phone` (24), `swapped_names` (21), `missing_address` (9), `typo_last` (4), `swapped_dob` (3), `old_address` (2).
  - **Concrete example (`REC_0019663` vs `REC_0019664`)**: `claims_payer<->clinic_portal` pair carrying `missing_member_id` + `missing_phone` + `nickname` + `typo_first` simultaneously — dropping phone and member ID while corrupting the first name.
- **Known Limitations**:
  1. When a record drops both phone and member ID while combining a nickname with a first-name typo (`REC_0019663`<->`REC_0019664`), Soundex + first-initial blocking can miss the candidate pair (`28` of `17,666` true dev pairs missed at blocking).
  2. Strict conflict guards intentionally trade a small amount of recall (`~0.38%` on `dev`) to keep false patient merges near zero (`FP=0` on `dev`, `FP=2` on `sealed_test`) in healthcare linking.
