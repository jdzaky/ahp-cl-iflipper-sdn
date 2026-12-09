#!/usr/bin/env python3
"""
Step 3 - Classification performance (Dataset A vs Dataset B).

Runs 5-fold StratifiedKFold (no shuffling) with Random Forest, Decision Tree and SVM
and reports, per fold: accuracy, macro-precision, macro-recall and weighted F1.

StandardScaler is inside the Pipeline and is fit only on the training fold data
(no leakage from test fold to scaling).

Outputs:
- 03_per_fold_scores.csv: per-fold scores for all models and metrics
- 03_metrics_summary.csv: mean and std per model and metric
"""

import json
import logging
import os
import sys
import traceback
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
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

DATASET_A = os.path.join(DATA_DIR, 'dataset_A_ahp.csv')
DATASET_B = os.path.join(DATA_DIR, 'dataset_B_ground_truth.csv')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_ESTIMATORS = 100
N_SPLITS = 5
N_JOBS = -1
STD_DDOF = 1  # 1 = sample SD (n-1), 0 = population SD (n)

FEATURE_COLS = [
    'throughput_mbps', 'latency_ms', 'packet_loss_percent',
    'jitter_ms', 'cpu_usage_percent', 'memory_usage_mb',
    'flow_setup_time_ms', 'nodes'
]
LABEL_COL = 'best_controller_label'


def make_models() -> Dict[str, Pipeline]:
    """Create fresh pipelines with StandardScaler fit per fold."""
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


def preprocess(df: pd.DataFrame, le: LabelEncoder) -> Tuple[np.ndarray, np.ndarray]:
    """Extract raw features and labels. Scaling is handled inside the Pipeline."""
    X = df[FEATURE_COLS].fillna(0).values
    y = le.transform(df[LABEL_COL])
    return X, y


def cv_all_metrics(model: Pipeline, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    """Return {metric_key: array of per-fold scores} from one 5-fold run."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=False)
    res = cross_validate(model, X, y, cv=cv, scoring=SCORERS, n_jobs=N_JOBS)
    return {key: np.asarray(res['test_' + key], dtype=float) for key in METRICS}


def run_all(df_a: pd.DataFrame, df_b: pd.DataFrame, le: LabelEncoder) -> Dict:
    X_a, y_a = preprocess(df_a, le)
    X_b, y_b = preprocess(df_b, le)
    results = {}

    for model_name in make_models():
        models_a = make_models()
        cv_a = cv_all_metrics(models_a[model_name], X_a, y_a)
        models_b = make_models()
        cv_b = cv_all_metrics(models_b[model_name], X_b, y_b)
        results[model_name] = {}
        for key, (label, _) in METRICS.items():
            scores_a = cv_a[key]
            scores_b = cv_b[key]
            results[model_name][key] = {
                'metric': label,
                'scores_a': [round(float(s), 4) for s in scores_a],
                'scores_b': [round(float(s), 4) for s in scores_b],
                'mean_a': round(float(scores_a.mean()), 4),
                'std_a': round(float(scores_a.std(ddof=STD_DDOF)), 4),
                'mean_b': round(float(scores_b.mean()), 4),
                'std_b': round(float(scores_b.std(ddof=STD_DDOF)), 4),
            }

    for model_name, per_metric in results.items():
        logger.info(f"\n  [{model_name}]")
        for r in per_metric.values():
            logger.info(f"  {r['metric']:<16} A={r['mean_a']:.4f}+-{r['std_a']:.4f}  "
                        f"B={r['mean_b']:.4f}+-{r['std_b']:.4f}")
    return results


def main() -> None:
    logger.info("=" * 70)
    logger.info("EVALUATION: RF, DT, SVM - accuracy, macro-precision, macro-recall, weighted F1")
    logger.info("5-fold StratifiedKFold (no shuffle), StandardScaler fit per-fold")
    logger.info("=" * 70)

    df_a = pd.read_csv(DATASET_A)
    df_b = pd.read_csv(DATASET_B)
    logger.info(f"Dataset A (AHP): {len(df_a)} samples")
    logger.info(f"Dataset B (GT):  {len(df_b)} samples")
    logger.info(f"SD of fold scores: ddof={STD_DDOF}")

    le = LabelEncoder().fit(df_a[LABEL_COL])
    logger.info(f"Label classes: {list(le.classes_)}")

    logger.info(f"\n=== {N_SPLITS}-FOLD CV, 4 METRICS x 3 MODELS ===")
    results = run_all(df_a, df_b, le)

    # Per-fold CSV (long format) and summary rows
    fold_rows, summary_rows = [], []
    for model_name, per_metric in results.items():
        for key, r in per_metric.items():
            for i in range(N_SPLITS):
                fold_rows.append({
                    'model': model_name, 'metric': r['metric'], 'fold': i + 1,
                    'dataset_a': r['scores_a'][i],
                    'dataset_b': r['scores_b'][i],
                    'diff_b_minus_a': round(r['scores_b'][i] - r['scores_a'][i], 4)
                })
            summary_rows.append({
                'model': model_name, 'metric': r['metric'],
                'mean_a': r['mean_a'], 'std_a': r['std_a'],
                'mean_b': r['mean_b'], 'std_b': r['std_b'],
                'mean_diff': round(r['mean_b'] - r['mean_a'], 4),
            })

    out_folds = os.path.join(OUTPUT_DIR, '03_per_fold_scores.csv')
    out_summary = os.path.join(OUTPUT_DIR, '03_metrics_summary.csv')
    pd.DataFrame(fold_rows).to_csv(out_folds, index=False)
    pd.DataFrame(summary_rows).to_csv(out_summary, index=False)

    # Console summary
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY (mean_diff = Dataset B - Dataset A)")
    logger.info("=" * 70)
    header = f"{'Model':<14}{'Metric':<17}{'A (mean+-SD)':<17}{'B (mean+-SD)':<17}{'Mean Diff':>10}"
    logger.info(header)
    logger.info("-" * len(header))
    for s in summary_rows:
        logger.info(f"{s['model']:<14}{s['metric']:<17}"
                    f"{s['mean_a']:.4f}+-{s['std_a']:.4f}   "
                    f"{s['mean_b']:.4f}+-{s['std_b']:.4f}   "
                    f"{s['mean_diff']:>10.4f}")
    logger.info(f"\nPer-fold scores: {out_folds}")
    logger.info(f"Summary:         {out_summary}")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)