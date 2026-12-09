#!/usr/bin/env python3
"""
Step 4 - Fairness audit of Random Forest predictions (Dataset A vs Dataset B).

Trains Random Forest on an 80/20 split and computes SPD, DI, EOD (one-vs-rest per
controller, worst case over classes) and Individual Fairness (k-NN) with topology
as the sensitive attribute.

Key revisions:
1) Individual Fairness uses binary label distance (0 if same prediction, 1 if different)
   instead of absolute difference of encoded labels, since controller labels are nominal.
2) IF is computed for multiple k values (3, 5, 10, 15, 20) to show results are not
   an artifact of using k=5 (same as iFlipper in the pipeline). EOD is independent of k.
3) Fairness audit is repeated over 10 train/test seeds with mean +/- SD reported,
   in addition to the single hold-out (seed=42) for backward compatibility.

Outputs:
- 04_fairness_results.json: single hold-out results
- 04_fairness_multiseed_results.json: 10-seed aggregated results
- 04_fairness_report.txt: human-readable summary
"""

import json
import logging
import os
import sys
import traceback
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASET_A = os.path.join(DATA_DIR, 'dataset_A_ahp.csv')
DATASET_A_CLEAN = os.path.join(DATA_DIR, 'dataset_clean_after_cl.csv')
DATASET_B = os.path.join(DATA_DIR, 'dataset_B_ground_truth.csv')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

FAIRNESS_CONFIG = {
    'privileged_groups': ['linear', 'star', 'tree'],
    'disadvantaged_groups': ['mesh', 'ring'],
    'sensitive_attr': 'topology_type'
}

FEATURE_COLS = [
    'throughput_mbps', 'latency_ms', 'packet_loss_percent',
    'jitter_ms', 'cpu_usage_percent', 'memory_usage_mb',
    'flow_setup_time_ms', 'nodes'
]

IF_K_PRIMARY = 5
IF_K_LIST = [3, 5, 10, 15, 20]

N_SEEDS = 10
SEED_LIST = list(range(10))


def load_dataset(filepath: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(filepath):
        logger.error(f"Dataset not found: {filepath}")
        return None
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} samples from {os.path.basename(filepath)}")
    return df


def calculate_individual_fairness(y_pred: np.ndarray, X_scaled: np.ndarray, k: int = 5) -> Tuple[float, Dict]:
    """Individual Fairness based on k-NN in feature space with binary label distance:
    d(pred_i, pred_j) = 0 if predictions equal, 1 if different (not absolute integer
    difference, which is meaningless for nominal labels). IF = 1 - weighted mean mismatch.
    """
    n = len(y_pred)
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, algorithm='ball_tree')
    nn.fit(X_scaled)
    _, indices = nn.kneighbors(X_scaled)

    mismatch = 0.0
    total_pairs = 0

    for i in range(n):
        for j_idx in range(1, k_eff):
            j = indices[i, j_idx]
            d_ij = 0.0 if int(y_pred[i]) == int(y_pred[j]) else 1.0
            mismatch += d_ij
            total_pairs += 1

    if total_pairs == 0:
        return 1.0, {'n_pairs': 0, 'k_used': k}

    if_score = 1.0 - (mismatch / total_pairs)
    return float(if_score), {
        'n_pairs': int(total_pairs),
        'k_used': k,
        'violation_rate': round(float(mismatch / total_pairs), 4)
    }


def calculate_if_multi_k(y_pred: np.ndarray, X_scaled: np.ndarray, k_list: List[int] = IF_K_LIST) -> Dict:
    """IF for multiple k values to show robustness against k choice."""
    out = {}
    for k in k_list:
        score, details = calculate_individual_fairness(y_pred, X_scaled, k=k)
        out[f'k{k}'] = {'individual_fairness': round(score, 4), **details}
    return out


def calculate_fairness_metrics(
    df_test: pd.DataFrame,
    sensitive_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
    X_test_scaled: np.ndarray,
    y_proba: np.ndarray,
    di_epsilon: float = 0
) -> Dict:
    privileged_mask = df_test[sensitive_col].isin(
        FAIRNESS_CONFIG['privileged_groups']).values
    disadvantaged_mask = df_test[sensitive_col].isin(
        FAIRNESS_CONFIG['disadvantaged_groups']).values

    n_priv = int(privileged_mask.sum())
    n_dis = int(disadvantaged_mask.sum())

    per_class = {}
    for class_idx, class_name in enumerate(class_names):
        y_true_fav = (y_true == class_idx).astype(int)
        y_pred_fav = (y_pred == class_idx).astype(int)

        p_fav_priv = y_pred_fav[privileged_mask].mean() if n_priv > 0 else 0
        p_fav_dis = y_pred_fav[disadvantaged_mask].mean() if n_dis > 0 else 0
        spd = abs(p_fav_dis - p_fav_priv)

        di = (p_fav_dis + di_epsilon) / (p_fav_priv + di_epsilon)

        priv_true_pos = privileged_mask & (y_true_fav == 1)
        dis_true_pos = disadvantaged_mask & (y_true_fav == 1)
        tpr_priv = y_pred_fav[priv_true_pos].mean() if priv_true_pos.sum() > 0 else 0
        tpr_dis = y_pred_fav[dis_true_pos].mean() if dis_true_pos.sum() > 0 else 0
        eod = abs(tpr_dis - tpr_priv)

        per_class[class_name] = {
            'p_favorable_privileged': round(float(p_fav_priv), 4),
            'p_favorable_disadvantaged': round(float(p_fav_dis), 4),
            'spd': round(float(spd), 4),
            'di': round(float(di), 4),
            'eod': round(float(eod), 4),
            'tpr_privileged': round(float(tpr_priv), 4),
            'tpr_disadvantaged': round(float(tpr_dis), 4),
            'spd_fair': bool(spd < 0.1),
            'di_fair': bool(0.8 <= di <= 1.2),
            'eod_fair': bool(eod < 0.1),
        }

    spd_by_class = {c: m['spd'] for c, m in per_class.items()}
    eod_by_class = {c: m['eod'] for c, m in per_class.items()}
    di_by_class = {c: m['di'] for c, m in per_class.items()}

    spd_worst_class = max(spd_by_class, key=spd_by_class.get)
    eod_worst_class = max(eod_by_class, key=eod_by_class.get)
    spd_agg = spd_by_class[spd_worst_class]
    eod_agg = eod_by_class[eod_worst_class]
    spd_mean = round(float(np.mean(list(spd_by_class.values()))), 4)
    eod_mean = round(float(np.mean(list(eod_by_class.values()))), 4)

    di_worst_class = max(di_by_class, key=lambda c: abs(di_by_class[c] - 1))
    di_agg = di_by_class[di_worst_class]

    # IF: primary (k=5) + multi-k sensitivity
    individual_fairness, if_details = calculate_individual_fairness(
        y_pred, X_test_scaled, k=IF_K_PRIMARY
    )
    if_multi_k = calculate_if_multi_k(y_pred, X_test_scaled, k_list=IF_K_LIST)

    spd_fair = bool(spd_agg < 0.1)
    di_fair = bool(0.8 <= di_agg <= 1.2)
    eod_fair = bool(eod_agg < 0.1)
    individual_fair = bool(individual_fairness > 0.9)

    fair_count = sum([spd_fair, di_fair, eod_fair, individual_fair])
    primary_fair = bool(eod_fair and individual_fair)
    primary_fair_count = sum([eod_fair, individual_fair])

    metrics = {
        'n_privileged': n_priv,
        'n_disadvantaged': n_dis,
        'per_class': per_class,
        'spd': round(float(spd_agg), 4),
        'spd_worst_class': spd_worst_class,
        'spd_mean_across_classes': spd_mean,
        'di': round(float(di_agg), 4),
        'di_worst_class': di_worst_class,
        'di_epsilon_used': di_epsilon,
        'eod': round(float(eod_agg), 4),
        'eod_worst_class': eod_worst_class,
        'eod_mean_across_classes': eod_mean,
        'individual_fairness': round(float(individual_fairness), 4),
        'if_n_pairs': if_details.get('n_pairs'),
        'if_k_used': if_details.get('k_used'),
        'if_violation_rate': if_details.get('violation_rate'),
        'if_multi_k': if_multi_k,
        'spd_fair': spd_fair,
        'di_fair': di_fair,
        'eod_fair': eod_fair,
        'individual_fair': individual_fair,
        'fair_count': fair_count,
        'primary_fair': primary_fair,
        'primary_fair_count': primary_fair_count,
        'primary_criteria_note': (
            "Primary criteria = EOD + IF (not SPD/DI). SPD/DI reported "
            "as descriptive complement: high values may reflect legitimate "
            "topology->controller patterns (see label_distribution_percent), "
            "not pure system bias. Must be explicitly justified in thesis."
        ),
        'if_k_sensitivity_note': (
            "IF computed for k=3,5,10,15,20 (not just k=5, same as iFlipper "
            "in CL pipeline) to show IF improvement on Dataset B is not an "
            "artifact of identical k. EOD is independent of k, so both metrics "
            "provide evidence from two independent directions."
        ),
    }

    logger.info(f"  [SPD] worst-case={spd_agg:.4f} (class: {spd_worst_class}) | "
                f"mean={spd_mean:.4f} | Fair: {spd_fair} [complement]")
    logger.info(f"  [DI]  worst-case={di_agg:.4f} (eps={di_epsilon}) "
                f"(class: {di_worst_class}) | Fair: {di_fair} [complement]")
    logger.info(f"  [EOD] worst-case={eod_agg:.4f} (class: {eod_worst_class}) | "
                f"mean={eod_mean:.4f} | Fair: {eod_fair} [PRIMARY, k-independent]")
    logger.info(f"  [IF]  k={IF_K_PRIMARY}: {individual_fairness:.4f} | Fair: {individual_fair} "
                f"[PRIMARY] (n_pairs={if_details.get('n_pairs')})")
    for kk, v in if_multi_k.items():
        logger.info(f"        IF ({kk}) = {v['individual_fairness']:.4f}  "
                    f"(violation_rate={v.get('violation_rate')})")
    for c, m in per_class.items():
        logger.info(f"    - {c}: SPD={m['spd']:.4f} DI={m['di']:.4f} EOD={m['eod']:.4f}")
    logger.info(f"  Fairness metrics achieved (4 metrics): {fair_count}/4")
    logger.info(f"  Primary fair (EOD+IF): {primary_fair_count}/2 -> {primary_fair}")

    return metrics


def evaluate_model(df: pd.DataFrame, dataset_name: str, random_state: int = 42) -> Optional[Dict]:
    if 'topology_type' not in df.columns:
        logger.error("topology_type column missing")
        return None
    if 'best_controller_label' not in df.columns:
        logger.error("best_controller_label column missing")
        return None

    df_features = df[FEATURE_COLS].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(df_features)

    le = LabelEncoder()
    y = le.fit_transform(df['best_controller_label'])

    indices = np.arange(len(df))

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=0.20, random_state=random_state
    )

    df_test = df.iloc[idx_test].reset_index(drop=True)

    results = {
        'dataset': dataset_name,
        'random_state': random_state,
        'n_samples': len(df),
        'n_features': len(FEATURE_COLS),
        'n_train': len(X_train),
        'n_test': len(X_test),
    }

    rf_model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1
    )
    try:
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)
        y_proba_rf = rf_model.predict_proba(X_test)

        results['rf_accuracy'] = round(accuracy_score(y_test, y_pred_rf), 4)
        results['rf_precision'] = round(precision_score(y_test, y_pred_rf, average='weighted', zero_division=0), 4)
        results['rf_recall'] = round(recall_score(y_test, y_pred_rf, average='weighted', zero_division=0), 4)
        results['rf_f1'] = round(f1_score(y_test, y_pred_rf, average='weighted', zero_division=0), 4)

        logger.info(f"{dataset_name} (seed={random_state}) - RF Accuracy:  {results['rf_accuracy']:.4f}")
        logger.info(f"{dataset_name} (seed={random_state}) - RF Precision: {results['rf_precision']:.4f}")
        logger.info(f"{dataset_name} (seed={random_state}) - RF Recall:    {results['rf_recall']:.4f}")
        logger.info(f"{dataset_name} (seed={random_state}) - RF F1-Score:  {results['rf_f1']:.4f}")

        logger.info(f"\n--- Fairness Metrics ({dataset_name}, seed={random_state}, RF predictions, one-vs-rest) ---")
        fairness = calculate_fairness_metrics(
            df_test, FAIRNESS_CONFIG['sensitive_attr'],
            y_test, y_pred_rf, le.classes_, X_test, y_proba_rf
        )
        results.update(fairness)

    except Exception as e:
        logger.error(f"RF evaluation error: {e}")
        results['error'] = str(e)

    dt_model = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    try:
        dt_model.fit(X_train, y_train)
        y_pred_dt = dt_model.predict(X_test)

        results['dt_accuracy'] = round(accuracy_score(y_test, y_pred_dt), 4)
        results['dt_precision'] = round(precision_score(y_test, y_pred_dt, average='weighted', zero_division=0), 4)
        results['dt_recall'] = round(recall_score(y_test, y_pred_dt, average='weighted', zero_division=0), 4)
        results['dt_f1'] = round(f1_score(y_test, y_pred_dt, average='weighted', zero_division=0), 4)

        logger.info(f"{dataset_name} (seed={random_state}) - DT Accuracy (baseline): {results['dt_accuracy']:.4f}")

    except Exception as e:
        logger.error(f"DT evaluation error: {e}")
        results['dt_error'] = str(e)

    return results


def multi_seed_audit(df: pd.DataFrame, dataset_name: str, seeds: List[int] = SEED_LIST) -> Optional[Tuple[Dict, List]]:
    """Repeat evaluate_model for multiple train/test seeds and aggregate mean +/- SD."""
    per_seed = []
    for seed in seeds:
        r = evaluate_model(df, dataset_name, random_state=seed)
        if r is not None and 'error' not in r:
            per_seed.append(r)

    if not per_seed:
        return None

    def agg(key: str) -> Optional[Dict]:
        vals = [r[key] for r in per_seed if key in r and r[key] is not None]
        if not vals:
            return None
        return {
            'mean': round(float(np.mean(vals)), 4),
            'sd': round(float(np.std(vals, ddof=1)), 4),
            'n_seeds': len(vals),
            'values': [round(float(v), 4) for v in vals]
        }

    def agg_if_k(k_key: str) -> Optional[Dict]:
        vals = [
            r['if_multi_k'][k_key]['individual_fairness']
            for r in per_seed if 'if_multi_k' in r and k_key in r['if_multi_k']
        ]
        if not vals:
            return None
        return {
            'mean': round(float(np.mean(vals)), 4),
            'sd': round(float(np.std(vals, ddof=1)), 4)
        }

    summary = {
        'dataset': dataset_name,
        'n_seeds': len(per_seed),
        'seeds': seeds,
        'rf_accuracy': agg('rf_accuracy'),
        'rf_f1': agg('rf_f1'),
        'spd': agg('spd'),
        'di': agg('di'),
        'eod': agg('eod'),
        'individual_fairness_k5': agg('individual_fairness'),
        'if_multi_k': {f'k{k}': agg_if_k(f'k{k}') for k in IF_K_LIST},
        'fair_count': agg('fair_count'),
    }

    logger.info(f"\n=== Multi-seed audit ({len(per_seed)} seeds) - {dataset_name} ===")
    for key in ['rf_accuracy', 'rf_f1', 'spd', 'di', 'eod', 'individual_fairness_k5']:
        a = summary[key]
        if a:
            logger.info(f"  {key:<24}: {a['mean']:.4f} +- {a['sd']:.4f}  (n_seed={a['n_seeds']})")
    for kk, a in summary['if_multi_k'].items():
        if a:
            logger.info(f"  IF ({kk}){'':<16}: {a['mean']:.4f} +- {a['sd']:.4f}")

    return summary, per_seed


def compare_datasets() -> Tuple[List, Dict]:
    logger.info("=" * 60)
    logger.info("DATASET EVALUATION: Comparing Dataset A vs Dataset B")
    logger.info("=" * 60)

    df_a = load_dataset(DATASET_A)
    df_b = load_dataset(DATASET_B)

    if df_a is None:
        logger.error("Dataset A not found.")
        return [], {}

    eval_results = []

    logger.info("\n--- Dataset A (AHP Labels), single hold-out seed=42 ---")
    results_a = evaluate_model(df_a, "Dataset A", random_state=42)
    if results_a:
        eval_results.append(results_a)

    results_b = None
    if df_b is not None:
        logger.info("\n--- Dataset B (Ground Truth: CL + iFlipper), single hold-out seed=42 ---")
        results_b = evaluate_model(df_b, "Dataset B", random_state=42)
        if results_b:
            eval_results.append(results_b)

        if results_a and results_b and 'spd' in results_a and 'spd' in results_b:
            logger.info("\n--- Fairness Improvement (RF predictions, single hold-out seed=42) ---")
            improvement_spd = abs(results_a['spd']) - abs(results_b['spd'])
            improvement_eod = abs(results_a['eod']) - abs(results_b['eod'])
            logger.info(f"SPD |A| - |B|: {improvement_spd:+.4f} [complement]")
            logger.info(f"EOD |A| - |B|: {improvement_eod:+.4f} [PRIMARY]")
            logger.info(f"Fair metrics achieved (4 metrics): {results_a['fair_count']}/4 -> {results_b['fair_count']}/4")
            logger.info(f"Primary fair (EOD+IF): {results_a['primary_fair_count']}/2 -> {results_b['primary_fair_count']}/2")
    else:
        logger.warning("Dataset B not found - skipping comparison")

    results_file = os.path.join(OUTPUT_DIR, '04_fairness_results.json')
    with open(results_file, 'w') as f:
        json.dump(eval_results, f, indent=2)
    logger.info(f"\nResults saved to {results_file}")

    # Multi-seed audit (10 seeds) for A and B
    logger.info("\n" + "=" * 60)
    logger.info(f"MULTI-SEED AUDIT ({N_SEEDS} seeds) - fairness stability")
    logger.info("=" * 60)
    multi_seed_results = {}
    out_a = multi_seed_audit(df_a, "Dataset A")
    if out_a:
        multi_seed_results['Dataset A'] = {'summary': out_a[0], 'per_seed': out_a[1]}
    if df_b is not None:
        out_b = multi_seed_audit(df_b, "Dataset B")
        if out_b:
            multi_seed_results['Dataset B'] = {'summary': out_b[0], 'per_seed': out_b[1]}

    if 'Dataset A' in multi_seed_results and 'Dataset B' in multi_seed_results:
        sa = multi_seed_results['Dataset A']['summary']
        sb = multi_seed_results['Dataset B']['summary']
        logger.info("\n--- Multi-seed comparison A vs B (mean +- SD over 10 seeds) ---")
        for key in ['rf_accuracy', 'rf_f1', 'spd', 'di', 'eod', 'individual_fairness_k5']:
            if sa[key] and sb[key]:
                logger.info(f"  {key:<24}: A={sa[key]['mean']:.4f}+-{sa[key]['sd']:.4f}  "
                            f"B={sb[key]['mean']:.4f}+-{sb[key]['sd']:.4f}")
        for kk in sa['if_multi_k']:
            if sa['if_multi_k'][kk] and sb['if_multi_k'][kk]:
                logger.info(f"  IF ({kk}){'':<16}: A={sa['if_multi_k'][kk]['mean']:.4f}  "
                            f"B={sb['if_multi_k'][kk]['mean']:.4f}")

    multi_seed_file = os.path.join(OUTPUT_DIR, '04_fairness_multiseed_results.json')
    with open(multi_seed_file, 'w') as f:
        json.dump(multi_seed_results, f, indent=2)
    logger.info(f"\nMulti-seed results saved to {multi_seed_file}")

    return eval_results, multi_seed_results


def generate_summary_report() -> None:
    results_file = os.path.join(OUTPUT_DIR, '04_fairness_results.json')
    if not os.path.exists(results_file):
        logger.error("No evaluation results found")
        return

    with open(results_file, 'r') as f:
        results = json.load(f)

    multi_seed_file = os.path.join(OUTPUT_DIR, '04_fairness_multiseed_results.json')
    multi_seed_results = None
    if os.path.exists(multi_seed_file):
        with open(multi_seed_file, 'r') as f:
            multi_seed_results = json.load(f)

    report = []
    report.append("=" * 60)
    report.append("THESIS EVALUATION SUMMARY REPORT")
    report.append("=" * 60)

    for res in results:
        report.append(f"\n--- {res.get('dataset', 'Unknown')} (single hold-out, seed={res.get('random_state')}) ---")
        report.append(f"  Samples: {res.get('n_samples', 'N/A')} (train={res.get('n_train','N/A')}, test={res.get('n_test','N/A')})")
        report.append(f"  Features: {res.get('n_features', 'N/A')}")

        if 'rf_accuracy' in res:
            report.append(f"  [Random Forest] Accuracy: {res['rf_accuracy']:.4f} | "
                           f"Precision: {res['rf_precision']:.4f} | "
                           f"Recall: {res['rf_recall']:.4f} | "
                           f"F1: {res['rf_f1']:.4f}")
        if 'dt_accuracy' in res:
            report.append(f"  [Decision Tree - baseline] Accuracy: {res['dt_accuracy']:.4f} | "
                           f"Precision: {res['dt_precision']:.4f} | "
                           f"Recall: {res['dt_recall']:.4f} | "
                           f"F1: {res['dt_f1']:.4f}")

        if 'spd' in res:
            di_str = f"{res['di']:.4f}" if np.isfinite(res['di']) else str(res['di'])
            report.append(f"  [Complement] SPD: {res['spd']:.4f} worst-class={res.get('spd_worst_class')} (fair={res['spd_fair']}) | "
                           f"DI: {di_str} worst-class={res.get('di_worst_class')} (fair={res['di_fair']}, eps={res.get('di_epsilon_used')})")
            report.append(f"  [Primary] EOD: {res['eod']:.4f} worst-class={res.get('eod_worst_class')} (fair={res['eod_fair']}) | "
                           f"IF (k={res.get('if_k_used')}): {res['individual_fairness']:.4f} (fair={res['individual_fair']})")
            if 'if_multi_k' in res:
                if_str = ", ".join(f"k={kk[1:]}:{v['individual_fairness']:.4f}"
                                    for kk, v in res['if_multi_k'].items())
                report.append(f"  [IF sensitivity to k] {if_str}")
            report.append(f"  Fairness metrics achieved (4 metrics): {res.get('fair_count','N/A')}/4")
            report.append(f"  Primary fair (EOD+IF): {res.get('primary_fair_count','N/A')}/2 -> {res.get('primary_fair')}")
            if 'per_class' in res:
                report.append("  Per-class detail (one-vs-rest):")
                for cls_name, cls_metrics in res['per_class'].items():
                    di_cls = cls_metrics['di']
                    di_cls_str = f"{di_cls:.4f}" if isinstance(di_cls, (int, float)) and np.isfinite(di_cls) else str(di_cls)
                    report.append(
                        f"    - {cls_name}: SPD={cls_metrics['spd']:.4f} "
                        f"DI={di_cls_str} EOD={cls_metrics['eod']:.4f}"
                    )

    if multi_seed_results:
        report.append("\n" + "=" * 60)
        report.append(f"MULTI-SEED AUDIT ({N_SEEDS} train/test splits) - stability")
        report.append("=" * 60)
        for ds_name, ds_data in multi_seed_results.items():
            s = ds_data['summary']
            report.append(f"\n--- {ds_name} (mean +- SD over {s['n_seeds']} seeds) ---")
            for key in ['rf_accuracy', 'rf_f1', 'spd', 'di', 'eod', 'individual_fairness_k5']:
                if s.get(key):
                    report.append(f"  {key:<24}: {s[key]['mean']:.4f} +- {s[key]['sd']:.4f}")
            for kk, a in s.get('if_multi_k', {}).items():
                if a:
                    report.append(f"  IF ({kk}): {a['mean']:.4f} +- {a['sd']:.4f}")

    report_text = "\n".join(report)
    print(report_text)

    report_file = os.path.join(OUTPUT_DIR, '04_fairness_report.txt')
    with open(report_file, 'w') as f:
        f.write(report_text)
    logger.info(f"Report saved to {report_file}")


def main() -> None:
    logger.info("Starting evaluation...")
    compare_datasets()
    generate_summary_report()
    logger.info("Evaluation complete")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        logger.error(traceback.format_exc())
        sys.exit(1)