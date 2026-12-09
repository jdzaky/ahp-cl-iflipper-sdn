#!/usr/bin/env python3
"""
Step 6 - Ablation: CL (sample removal) vs iFlipper (label flipping).

Goal: determine whether the score improvement on Dataset B comes from SAMPLE
REMOVAL (CL step) or LABEL FLIPPING (iFlipper step), and address the criticism
that Dataset A and Dataset B have different sample sizes (1050 vs 833).

No new dataset is created. Uses three existing datasets:
- A:      dataset_A_ahp.csv           (1050 samples, original AHP labels, before pipeline)
- CLEAN:  dataset_clean_after_cl.csv  (833 samples, AFTER CL sample removal, AHP labels unchanged)
- B:      dataset_B_ground_truth.csv  (833 samples, AFTER CL + iFlipper, ground truth)

Since CLEAN and B share the EXACT SAME samples (833, AHP labels vs flipped labels),
CLEAN vs B is a pure paired test isolating iFlipper (same samples, only labels differ).
A vs CLEAN isolates sample removal effect (same labels, different samples).

Methodology (models, CV, scaling) matches 03_cv_f1_paired_ttest.py:
StandardScaler inside Pipeline, fit per-fold; 5-fold StratifiedKFold (no shuffle);
RF, DT, SVM. CLEAN vs B paired (identical samples/indices). A vs CLEAN unpaired
(Welch's t-test, different n).
"""

import json
import logging
import os
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, make_scorer,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    'A': os.path.join(DATA_DIR, 'dataset_A_ahp.csv'),
    'CLEAN': os.path.join(DATA_DIR, 'dataset_clean_after_cl.csv'),
    'B': os.path.join(DATA_DIR, 'dataset_B_ground_truth.csv'),
}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_ESTIMATORS = 100
N_SPLITS = 5
N_JOBS = -1
ALPHA = 0.05
CONF_LEVEL = 0.95
STD_DDOF = 1

FEATURE_COLS = [
    'throughput_mbps', 'latency_ms', 'packet_loss_percent',
    'jitter_ms', 'cpu_usage_percent', 'memory_usage_mb',
    'flow_setup_time_ms', 'nodes'
]
LABEL_COL = 'best_controller_label'


def make_models() -> Dict[str, Pipeline]:
    return {
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        ]),
        'Decision Tree': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE)),
        ]),
    }


METRICS = {
    'accuracy': ('Accuracy', make_scorer(accuracy_score)),
    'precision_macro': ('Macro-precision', make_scorer(precision_score, average='macro', zero_division=0)),
    'recall_macro': ('Macro-recall', make_scorer(recall_score, average='macro', zero_division=0)),
    'f1_weighted': ('Weighted F1', make_scorer(f1_score, average='weighted', zero_division=0)),
}
SCORERS = {key: spec[1] for key, spec in METRICS.items()}


def holm_adjust(p_values: list) -> list:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def preprocess(df: pd.DataFrame, le: LabelEncoder) -> Tuple[np.ndarray, np.ndarray]:
    X = df[FEATURE_COLS].fillna(0).values
    y = le.transform(df[LABEL_COL])
    return X, y


def cv_all_metrics(model: Pipeline, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=False)
    res = cross_validate(model, X, y, cv=cv, scoring=SCORERS, n_jobs=N_JOBS)
    return {key: np.asarray(res['test_' + key], dtype=float) for key in METRICS}


def paired_test(scores_ref: np.ndarray, scores_new: np.ndarray, label_ref: str, label_new: str) -> Dict:
    """Paired t-test for two datasets with identical samples and fold indices
    (CLEAN vs B: same samples, only labels differ)."""
    d = scores_new - scores_ref
    n = len(d)
    df = n - 1
    d_bar = float(d.mean())
    s_d = float(d.std(ddof=1))

    t_stat, p_value = stats.ttest_rel(scores_new, scores_ref, alternative='two-sided')
    t_crit = stats.t.ppf(1 - (1 - CONF_LEVEL) / 2, df)
    se = s_d / np.sqrt(n)
    ci_low, ci_high = d_bar - t_crit * se, d_bar + t_crit * se

    return {
        'comparison': f'{label_new} - {label_ref} (paired, identical samples)',
        'n_pairs': n,
        'df': df,
        'scores_ref': [round(float(s), 4) for s in scores_ref],
        'scores_new': [round(float(s), 4) for s in scores_new],
        'mean_ref': round(float(scores_ref.mean()), 4),
        'std_ref': round(float(scores_ref.std(ddof=STD_DDOF)), 4),
        'mean_new': round(float(scores_new.mean()), 4),
        'std_new': round(float(scores_new.std(ddof=STD_DDOF)), 4),
        'd_bar': round(d_bar, 4),
        't_stat': round(float(t_stat), 4),
        'p_value': round(float(p_value), 4),
        'p_raw': float(p_value),
        'ci95_low': round(float(ci_low), 4),
        'ci95_high': round(float(ci_high), 4),
        'n_positive_folds': int((d > 0).sum()),
    }


def welch_test(scores_ref: np.ndarray, scores_new: np.ndarray, label_ref: str, label_new: str) -> Dict:
    """Welch's t-test (unpaired, unequal variance) for datasets with different
    samples and sizes (A vs CLEAN: different n due to CL sample removal)."""
    t_stat, p_value = stats.ttest_ind(scores_new, scores_ref, equal_var=False, alternative='two-sided')
    return {
        'comparison': f'{label_new} - {label_ref} (unpaired/Welch, different samples)',
        'n_ref': len(scores_ref),
        'n_new': len(scores_new),
        'mean_ref': round(float(scores_ref.mean()), 4),
        'std_ref': round(float(scores_ref.std(ddof=STD_DDOF)), 4),
        'mean_new': round(float(scores_new.mean()), 4),
        'std_new': round(float(scores_new.std(ddof=STD_DDOF)), 4),
        'd_bar': round(float(scores_new.mean() - scores_ref.mean()), 4),
        't_stat': round(float(t_stat), 4),
        'p_value': round(float(p_value), 4),
        'p_raw': float(p_value),
    }


def run_ablation():
    dfs = {k: pd.read_csv(v) for k, v in DATASETS.items()}
    le = LabelEncoder().fit(dfs['A'][LABEL_COL])
    logger.info(f"Label classes: {list(le.classes_)}")
    for k, df in dfs.items():
        logger.info(f"Dataset {k}: {len(df)} samples")

    cv_scores = {}
    for ds_name, df in dfs.items():
        X, y = preprocess(df, le)
        cv_scores[ds_name] = {}
        for model_name in make_models():
            pipe = make_models()[model_name]
            cv_scores[ds_name][model_name] = cv_all_metrics(pipe, X, y)

    # (1) CLEAN vs B: paired, isolates iFlipper effect (identical samples)
    results_flip = {}
    for model_name in make_models():
        results_flip[model_name] = {}
        for key, (label, _) in METRICS.items():
            r = paired_test(cv_scores['CLEAN'][model_name][key],
                            cv_scores['B'][model_name][key], 'CLEAN', 'B')
            r['metric'] = label
            results_flip[model_name][key] = r

    # (2) A vs CLEAN: unpaired/Welch, isolates CL sample removal effect
    results_clean = {}
    for model_name in make_models():
        results_clean[model_name] = {}
        for key, (label, _) in METRICS.items():
            r = welch_test(cv_scores['A'][model_name][key],
                           cv_scores['CLEAN'][model_name][key], 'A', 'CLEAN')
            r['metric'] = label
            results_clean[model_name][key] = r

    # Holm correction per test family (12 tests each: 3 models x 4 metrics)
    for results, name in [(results_flip, 'flip'), (results_clean, 'clean')]:
        index = [(m, k) for m in results for k in results[m]]
        adjusted = holm_adjust([results[m][k]['p_raw'] for m, k in index])
        for (m, k), p_adj in zip(index, adjusted):
            r = results[m][k]
            r['p_holm'] = round(float(p_adj), 4)
            r['significant_raw'] = bool(r['p_raw'] < ALPHA)
            r['significant_holm'] = bool(p_adj < ALPHA)
            del r['p_raw']

    # Summary: mean per dataset per stage
    summary_rows = []
    for model_name in make_models():
        for key, (label, _) in METRICS.items():
            summary_rows.append({
                'model': model_name,
                'metric': label,
                'mean_A': round(float(cv_scores['A'][model_name][key].mean()), 4),
                'mean_CLEAN': round(float(cv_scores['CLEAN'][model_name][key].mean()), 4),
                'mean_B': round(float(cv_scores['B'][model_name][key].mean()), 4),
                'delta_CL_only (CLEAN - A)': round(
                    float(cv_scores['CLEAN'][model_name][key].mean() - cv_scores['A'][model_name][key].mean()), 4),
                'delta_iFlipper_only (B - CLEAN)': round(
                    float(cv_scores['B'][model_name][key].mean() - cv_scores['CLEAN'][model_name][key].mean()), 4),
                'delta_total (B - A)': round(
                    float(cv_scores['B'][model_name][key].mean() - cv_scores['A'][model_name][key].mean()), 4),
            })
    summary_df = pd.DataFrame(summary_rows)

    return cv_scores, results_flip, results_clean, summary_df


def main():
    logger.info("=" * 70)
    logger.info("ABLATION: CL (sample removal) vs iFlipper (label flipping)")
    logger.info("Uses existing datasets A, CLEAN (post-CL), B (post-CL+iFlipper).")
    logger.info("CLEAN vs B = paired (identical samples, isolates iFlipper).")
    logger.info("A vs CLEAN = unpaired/Welch (different n, isolates sample removal).")
    logger.info("=" * 70)

    cv_scores, results_flip, results_clean, summary_df = run_ablation()

    logger.info("\n--- Mean per stage (see which step drives score increase) ---")
    logger.info("\n" + summary_df.to_string(index=False))

    logger.info("\n--- (1) CLEAN vs B: pure iFlipper effect (identical samples, paired t-test) ---")
    for model_name, per_metric in results_flip.items():
        logger.info(f"\n  [{model_name}]")
        for r in per_metric.values():
            logger.info(f"  {r['metric']:<16} CLEAN={r['mean_ref']:.4f}  B={r['mean_new']:.4f}  "
                        f"D_bar={r['d_bar']:.4f}  t({r['df']})={r['t_stat']:.4f}  "
                        f"p={r['p_value']:.4f}  p_Holm={r['p_holm']:.4f}  "
                        f"95% CI=[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]")

    logger.info("\n--- (2) A vs CLEAN: pure sample removal effect (unpaired/Welch) ---")
    for model_name, per_metric in results_clean.items():
        logger.info(f"\n  [{model_name}]")
        for r in per_metric.values():
            logger.info(f"  {r['metric']:<16} A={r['mean_ref']:.4f} (n={r['n_ref']})  "
                        f"CLEAN={r['mean_new']:.4f} (n={r['n_new']})  "
                        f"D_bar={r['d_bar']:.4f}  t={r['t_stat']:.4f}  "
                        f"p={r['p_value']:.4f}  p_Holm={r['p_holm']:.4f}")

    # Save outputs
    out_json = os.path.join(OUTPUT_DIR, '06_ablation_cl_vs_iflipper.json')
    with open(out_json, 'w') as f:
        json.dump({
            'note': 'Ablation without new dataset: A (1050, AHP labels), CLEAN (833, AHP labels post-CL), '
                    'B (833, ground truth post-CL+iFlipper). CLEAN vs B = paired (identical samples, '
                    'isolates iFlipper). A vs CLEAN = unpaired/Welch (different n, isolates CL sample removal).',
            'results_iflipper_effect_CLEAN_vs_B': results_flip,
            'results_cl_sample_removal_effect_A_vs_CLEAN': results_clean,
        }, f, indent=2)

    summary_df.to_csv(os.path.join(OUTPUT_DIR, '06_ablation_summary.csv'), index=False)

    logger.info(f"\nFull results: {out_json}")
    logger.info(f"Summary CSV:  {os.path.join(OUTPUT_DIR, '06_ablation_summary.csv')}")


if __name__ == '__main__':
    main()