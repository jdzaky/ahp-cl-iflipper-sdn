# Fair Ground Truth for SDN Controller Selection: Data and Code

Data and code accompanying the paper **Reducing Topology Bias in AHP-Based Labels for SDN Controller Selection Using Confident Learning and iFlipper**.

This package contains:
- SDN controller measurements (Ryu, ONOS, Floodlight)
- AHP labels (Dataset A)
- Pipeline that cleans and repairs labels with Confident Learning and iFlipper (Dataset B, ground truth)
- Scripts producing accuracy, fairness, feature importance, and ablation results

## Repository Layout

```
.
├── README.md
├── LICENSE              (MIT, source code)
├── LICENSE-DATA         (CC BY 4.0, data and result files)
├── requirements.txt
└── sdn-all-data/
    ├── code/
    │   ├── 01_simulate_and_label_ahp.py          # Data collection (Mininet + Docker) and AHP labelling
    │   ├── 02_confident_learning_iflipper.py     # Confident Learning + iFlipper (Dataset A -> Dataset B)
    │   ├── 03_cv_f1_paired_ttest.py              # 5-fold CV accuracy, macro-precision, macro-recall, weighted F1
    │   ├── 04_fairness_metrics.py                # SPD, DI, EOD, Individual Fairness of Random Forest
    │   ├── 05_feature_importance_mdi.py          # MDI feature importance, rank of "nodes" feature
    │   └── 06_ablation_cl_vs_iflipper.py         # Ablation: CL sample removal vs iFlipper label flipping
    │
    ├── data/
    │   ├── dataset_A_ahp.csv                     # 1,050 samples with AHP labels (Dataset A)
    │   ├── dataset_clean_after_cl.csv            # 833 samples after Confident Learning (CL only)
    │   └── dataset_B_ground_truth.csv            # 833 samples after iFlipper (Dataset B, ground truth)
    │
    └── results/
        ├── 02_pipeline_summary.json              # Sample counts after each pipeline stage
        ├── 03_metrics_paired_ttest_results.json  # Per-fold scoresfor all models/metrics
        ├── 03_per_fold_scores.csv                # Per-fold scores of 4 metrics on Dataset A and B
        ├── 03_metrics_summary.csv                # Mean, SD, mean diff per model/metric
        ├── 03_latex_rows.tex                     # Table rows used in the paper
        ├── 04_fairness_results.json              # Single hold-out (seed=42) fairness metrics
        ├── 04_fairness_multiseed_results.json    # 10-seed aggregated fairness metrics (mean ± SD)
        ├── 04_fairness_report.txt                # Human-readable summary report
        ├── 05_feature_importance_mdi_vs_permutation.csv  # MDI vs permutation importance comparison
        ├── 06_ablation_cl_vs_iflipper.json       # Ablation results (CL vs iFlipper effects)
        ├── 06_ablation_summary.csv               # Ablation summary table
        └── logs_NetSimulationandLabelAHP/        # Original data collection logs (10 batches)
            ├── generation_ahp.log
            ├── generation_ahp_batch1.log
            ├── generation_ahp_batch2.log
            ├── generation_ahp_batch3.log
            ├── generation_ahp_batch4.log
            ├── generation_ahp_batch5.log
            ├── generation_ahp_batch6.log
            ├── generation_ahp_batch7.log
            ├── generation_ahp_batch8.log
            ├── generation_ahp_batch9.log
            ├── generation_ahp_batch10.log
            ├── generation_ahp_batchtest.log
            ├── generation_ahp_batchtest2.log
            └── generation_ahp_batchtestx.log
```

## Data Description

`dataset_A_ahp.csv` contains one row per controller and scenario run (3 controllers × 175 scenarios × 2 runs = 1,050 rows).
`dataset_B_ground_truth.csv` has the same columns plus `iflipper_applied`.

| Column | Description |
|---|---|
| `sample_id` | Counter inside one collection batch (not unique in combined file; values 1–165, each repeated up to 10 times) |
| `iteration` | Always 1 (second run collected as separate batch) |
| `timestamp` | Measurement time (ISO 8601) |
| `controller_name` | `ryu`, `onos`, or `floodlight` |
| `scenario_name` | Scenario identifier, e.g., `Star_8n_5M` |
| `nodes` | Number of nodes in topology |
| `topology_type` | `star`, `linear`, `tree` (privileged) or `ring`, `mesh` (disadvantaged) |
| `bandwidth_demand` | Link bandwidth, e.g., `5M` |
| `throughput_mbps` | TCP throughput via iperf3 (Mbps) |
| `latency_ms` | Mean of 15 ping round trips (ms) |
| `packet_loss_percent` | UDP packet loss via iperf3 at scenario bandwidth (%) |
| `jitter_ms` | Ping mean deviation / √2 (ms) |
| `cpu_usage_percent` | 95th percentile controller container CPU (%) |
| `memory_usage_mb` | 95th percentile controller container memory (MB) |
| `flow_setup_time_ms` | Time to install test flow + pass one ping (ms) |
| `score_reliability`, `score_compliance`, `score_efficiency`, `score_stability` | Normalized AHP criterion scores (0–1) |
| `ahp_score` | Final AHP score: 0.724×compliance + 0.193×efficiency + 0.083×stability |
| `best_controller_label` | Winning controller (target label) |
| `score_gap` | Difference between best and second AHP score |
| `resource_method` | How CPU/memory obtained (`hybrid_p95`, or `NONE` if no sample) |
| `connectivity_status` | `CONTROLLER` or `STANDALONE` (fallback mode) |
| `iflipper_applied` | Only in Dataset B. `True` if iFlipper changed the label (225 rows) |

Dataset A is the concatenation of 10 collection batches (5 topology families × 2 runs).
Dataset B is an ordered subset of Dataset A; rows match on `(scenario_name, controller_name, timestamp)`.

## Requirements

- Python 3.9+ and packages in `requirements.txt` (steps 2–6)
- Step 1 additionally needs: Linux with root, Docker, Mininet (Python API), Open vSwitch, iperf3, arping
- Paper environment: Ubuntu 24.04 LTS, Intel Core i5-1035G1, 8 GB RAM, OpenFlow 1.3, one Docker container per controller limited to 2 CPU cores / 2 GB RAM
- Controller images: `osrg/ryu:latest`, `latarc/floodlight:latest`, `latarc/onos:latest`

```bash
python3 -m venv .venv --system-site-packages  # --system-site-packages needed for Mininet API (step 1)
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run

All scripts resolve data paths from their own location; run from any directory.

```bash
cd sdn-all-data/code

# Step 1 (optional, long-running, root): collect and label one topology family, one run
sudo ../../.venv/bin/python 01_simulate_and_label_ahp.py --topology star --run 1
#   topology: star | linear | tree | ring | mesh  (run each family twice: --run 1 and --run 2)
#   output:   sdn-all-data/data/raw/sdn_dataset_ahp_<topology>_run<run>.csv

# Step 2: Dataset A -> cleaned data -> Dataset B (~2 minutes)
python3 02_confident_learning_iflipper.py

# Steps 3–6: evaluation
python3 03_cv_f1_paired_ttest.py
python3 04_fairness_metrics.py
python3 05_feature_importance_mdi.py
python3 06_ablation_cl_vs_iflipper.py
```

Steps 2–6 write outputs to `sdn-all-data/data/` and `sdn-all-data/results/`, overwriting released files with the same names.
Step 3 writes four files: `03_metrics_paired_ttest_results.json`, `03_per_fold_scores.csv`, `03_metrics_summary.csv`, `03_latex_rows.tex`.
Run in a repository copy if you want to preserve released files. Step 5 prints tables to console.

### What Step 3 Computes

For Random Forest, Decision Tree, and SVM: 5-fold `StratifiedKFold` (no shuffling) on Dataset A and Dataset B.
Records accuracy, macro-precision, macro-recall, weighted F1 per fold.
For each model/metric: two-sided paired t-test on per-fold differences (B − A, 4 dof), 95% CI of mean difference.
12 p-values (3 models × 4 metrics) adjusted together with Holm step-down method.
Console sanity check: weighted F1 means should be RF 0.4061–0.8224, DT 0.4252–0.7464, SVM 0.4033–0.8196.

### What Step 4 Computes

Trains Random Forest on 80/20 split (`random_state=42`), `class_weight="balanced"`.
Computes SPD, DI, EOD (one-vs-rest per controller, worst case over 3 classes) and Individual Fairness (k-NN).
- SPD/DI: reported as descriptive complement (high values may reflect legitimate topology→controller patterns)
- EOD/IF: primary criteria (EOD is k-independent; IF uses binary label distance, not integer difference)
- IF computed for k ∈ {3,5,10,15,20} to show robustness against k=5 (same as iFlipper)
- Multi-seed audit: repeated over 10 train/test seeds (0–9), mean ± SD reported

### What Step 6 Computes (Ablation)

No new dataset created. Uses three existing datasets:
- A: 1050 samples, original AHP labels
- CLEAN: 833 samples, AHP labels after CL sample removal
- B: 833 samples, ground truth after CL + iFlipper

Comparisons:
- CLEAN vs B: **paired** t-test (identical samples, isolates iFlipper label flipping)
- A vs CLEAN: **Welch's** t-test (different n, isolates CL sample removal)
- Holm correction applied separately to each family of 12 tests (3 models × 4 metrics)

## Reproducibility Notes

- **Row order matters.** 5-fold `StratifiedKFold` uses `shuffle=False`; folds fixed by CSV row order. Do not sort/shuffle files.
- **Seeds.** All models and 80/20 split (step 4) use `random_state=42`. Multi-seed audit uses seeds 0–9.
- **Standardisation.** Steps 3, 4, 6 standardise features on whole dataset before splitting (step 3: inside Pipeline per-fold; step 5: raw features).
- **Standard deviation.** Sample SD (`ddof=1`) used throughout. Controlled by `STD_DDOF` in steps 3 and 6.
- **Paired tests.** Fold i of Dataset A paired with fold i of Dataset B. Test sets differ (Dataset B has 833 repaired samples; folds share training data). p-values and CIs indicate consistent gain, not confirmed significance.
- **Multiple testing.** Holm correction over all 12 tests of step 3 (3 models × 4 metrics) as one family. 95% CIs not adjusted. In released run all 12 tests have p < 0.05 before and after correction.
- **Macro metrics.** Macro-precision/recall use `zero_division=0`. Weighted recall = accuracy for multi-class; macro-recall reported instead.
- **Fairness audit.** Step 4 uses one 80/20 hold-out split, RF with `class_weight="balanced"`. SPD, DI, EOD one-vs-rest per controller, worst case over 3 classes. DI uses no smoothing (`di_epsilon=0`).
- **Individual Fairness.** IF = 1 − weighted mean of binary label distance over 5 nearest neighbours (k=5 primary). Binary distance: 0 if same prediction, 1 if different (not absolute integer difference, since labels are nominal).
- **Controller images** use `latest` tag; digests not recorded. New collection runs may differ from released data.
- **Console messages** in some scripts are partly Indonesian (original run messages).

## License

Source code: MIT License (`LICENSE`).
Data and result files: CC BY 4.0 (`LICENSE-DATA`).

## Citation

Details to be added after publication.