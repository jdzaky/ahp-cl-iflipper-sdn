#!/usr/bin/env python3
"""
Step 5 - Feature importance of Random Forest (Dataset A vs Dataset B).

Fits Random Forest on every training fold of a 5-fold StratifiedKFold (no shuffling),
aggregates Mean Decrease in Impurity (MDI) per feature, and tracks the rank of the
'nodes' feature (topology proxy). Also computes permutation importance on test folds
as a bias-resistant comparison. Prints tables to console and saves CSV for appendix.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

FEATURE_COLS = [
    'throughput_mbps', 'latency_ms', 'packet_loss_percent',
    'jitter_ms', 'cpu_usage_percent', 'memory_usage_mb',
    'flow_setup_time_ms', 'nodes'
]

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH_A = os.path.join(ROOT_DIR, 'data', 'dataset_A_ahp.csv')
PATH_B = os.path.join(ROOT_DIR, 'data', 'dataset_B_ground_truth.csv')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS_PERM = 20
PERM_SCORING = 'f1_weighted'


def get_feature_importance_cv(df: pd.DataFrame, label: str):
    le = LabelEncoder()
    X = df[FEATURE_COLS].values
    y = le.fit_transform(df['best_controller_label'].values)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=False)

    fold_importances = []
    perm_importances = []
    nodes_ranks_mdi = []
    nodes_ranks_perm = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)

        # MDI (in-sample, computed on training data)
        imp_mdi = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
        fold_importances.append(imp_mdi)
        rank_mdi = imp_mdi.sort_values(ascending=False).index.get_loc('nodes') + 1
        nodes_ranks_mdi.append(rank_mdi)

        # Permutation importance (out-of-sample, computed on test data)
        perm = permutation_importance(
            rf, X_test, y_test,
            n_repeats=N_REPEATS_PERM,
            random_state=RANDOM_STATE,
            scoring=PERM_SCORING,
            n_jobs=-1
        )
        imp_perm = pd.Series(perm.importances_mean, index=FEATURE_COLS)
        perm_importances.append(imp_perm)
        rank_perm = imp_perm.sort_values(ascending=False).index.get_loc('nodes') + 1
        nodes_ranks_perm.append(rank_perm)

    imp_matrix = pd.DataFrame(fold_importances)
    imp_mean = imp_matrix.mean().sort_values(ascending=False)
    imp_std = imp_matrix.std().reindex(imp_mean.index)

    perm_matrix = pd.DataFrame(perm_importances)
    perm_mean = perm_matrix.mean().sort_values(ascending=False)
    perm_std = perm_matrix.std().reindex(perm_mean.index)

    print(f"\n=== Feature Importance (5-fold CV, mean +- std) — {label} ===")
    print(f"{'Feature':<25} {'MDI mean':>9} {'MDI std':>9}  {'Rank':>5}")
    print("-" * 52)
    for rank, feat in enumerate(imp_mean.index, 1):
        marker = " <-- TOPOLOGY PROXY" if feat == 'nodes' else ""
        print(f"{feat:<25} {imp_mean[feat]:>9.4f} {imp_std[feat]:>9.4f}  {rank:>5}{marker}")

    print(f"\n=== Permutation Importance (5-fold CV, out-of-sample, {PERM_SCORING}, "
          f"{N_REPEATS_PERM} repeats) — {label} ===")
    print(f"{'Feature':<25} {'Perm mean':>10} {'Perm std':>10}  {'Rank':>5}")
    print("-" * 56)
    for rank, feat in enumerate(perm_mean.index, 1):
        marker = " <-- TOPOLOGY PROXY" if feat == 'nodes' else ""
        print(f"{feat:<25} {perm_mean[feat]:>10.4f} {perm_std[feat]:>10.4f}  {rank:>5}{marker}")

    print(f"\nRank 'nodes' per fold (MDI)        : {nodes_ranks_mdi}")
    print(f"Rank 'nodes' mean (MDI)            : {np.mean(nodes_ranks_mdi):.1f} "
          f"(std={np.std(nodes_ranks_mdi, ddof=1):.2f})")
    print(f"Rank 'nodes' per fold (Permutation): {nodes_ranks_perm}")
    print(f"Rank 'nodes' mean (Permutation)    : {np.mean(nodes_ranks_perm):.1f} "
          f"(std={np.std(nodes_ranks_perm, ddof=1):.2f})")

    return imp_mean, imp_std, nodes_ranks_mdi, perm_mean, perm_std, nodes_ranks_perm


def compare_importance(
    imp_a, imp_b, ranks_a, ranks_b,
    perm_a, perm_b, perm_ranks_a, perm_ranks_b
):
    print("\n=== Feature Importance Comparison (MDI): Dataset A vs Dataset B ===")
    print(f"{'Feature':<25} {'A (mean)':>10} {'B (mean)':>10} {'Delta':>10}")
    print("-" * 60)
    for feat in FEATURE_COLS:
        val_a = imp_a[feat]
        val_b = imp_b[feat]
        delta = val_b - val_a
        marker = " <--" if feat == 'nodes' else ""
        print(f"{feat:<25} {val_a:>10.4f} {val_b:>10.4f} {delta:>+10.4f}{marker}")

    print("\n=== Feature Importance Comparison (Permutation): Dataset A vs Dataset B ===")
    print(f"{'Feature':<25} {'A (mean)':>10} {'B (mean)':>10} {'Delta':>10}")
    print("-" * 60)
    for feat in FEATURE_COLS:
        val_a = perm_a[feat]
        val_b = perm_b[feat]
        delta = val_b - val_a
        marker = " <--" if feat == 'nodes' else ""
        print(f"{feat:<25} {val_a:>10.4f} {val_b:>10.4f} {delta:>+10.4f}{marker}")

    rank_a_mdi = list(imp_a.index).index('nodes') + 1
    rank_b_mdi = list(imp_b.index).index('nodes') + 1
    rank_a_perm = list(perm_a.index).index('nodes') + 1
    rank_b_perm = list(perm_b.index).index('nodes') + 1

    pct_change_mdi = ((imp_b['nodes'] - imp_a['nodes']) / imp_a['nodes']) * 100
    pct_change_perm = ((perm_b['nodes'] - perm_a['nodes']) / perm_a['nodes']) * 100 if perm_a['nodes'] != 0 else float('nan')

    print(f"\nRank 'nodes' (MDI, by mean):     Dataset A = #{rank_a_mdi}, Dataset B = #{rank_b_mdi}")
    print(f"Rank 'nodes' (Permutation, by mean): Dataset A = #{rank_a_perm}, Dataset B = #{rank_b_perm}")
    print(f"Change in 'nodes' importance (MDI, mean):     {pct_change_mdi:+.1f}%")
    print(f"Change in 'nodes' importance (Permutation, mean): {pct_change_perm:+.1f}%")
    print(f"Rank stability 'nodes' per fold (MDI) - Dataset A: {ranks_a}")
    print(f"Rank stability 'nodes' per fold (MDI) - Dataset B: {ranks_b}")
    print(f"Rank stability 'nodes' per fold (Perm) - Dataset A: {perm_ranks_a}")
    print(f"Rank stability 'nodes' per fold (Perm) - Dataset B: {perm_ranks_b}")

    agreement_note = (
        "If rank and direction of change for 'nodes' agree between MDI and "
        "permutation importance, the finding is robust against MDI bias "
        "toward high-cardinality/variance features."
    )
    print(f"\nNote: {agreement_note}")

    # Save to CSV for appendix
    out = pd.DataFrame({
        'feature': FEATURE_COLS,
        'mdi_A': [imp_a[f] for f in FEATURE_COLS],
        'mdi_B': [imp_b[f] for f in FEATURE_COLS],
        'perm_A': [perm_a[f] for f in FEATURE_COLS],
        'perm_B': [perm_b[f] for f in FEATURE_COLS],
    })
    out_path = os.path.join(OUTPUT_DIR, '05_feature_importance_mdi_vs_permutation.csv')
    out.to_csv(out_path, index=False)
    print(f"\nTable saved to {out_path}")


def main():
    df_a = pd.read_csv(PATH_A)
    df_b = pd.read_csv(PATH_B)

    imp_a, std_a, ranks_a, perm_a, perm_std_a, perm_ranks_a = get_feature_importance_cv(
        df_a, "Dataset A (AHP — before pipeline)"
    )
    imp_b, std_b, ranks_b, perm_b, perm_std_b, perm_ranks_b = get_feature_importance_cv(
        df_b, "Dataset B (Ground Truth — after pipeline)"
    )

    compare_importance(imp_a, imp_b, ranks_a, ranks_b, perm_a, perm_b, perm_ranks_a, perm_ranks_b)


if __name__ == '__main__':
    main()