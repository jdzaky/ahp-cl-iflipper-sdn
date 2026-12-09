#!/usr/bin/env python3
# Step 4 - confusion matrix and per-class F1 (Dataset A vs Dataset B), descriptive only.
# Same preprocessing, models and CV scheme as 03_cv_f1_paired_ttest.py.
#
# REVISI:
# 1) StandardScaler di-fit hanya pada data latih tiap fold (dipindah ke dalam Pipeline),
#    konsisten dengan skrip 03 yang sudah direvisi. Sebelumnya scaler di-fit pada
#    seluruh dataset sebelum CV.
# 2) Ditambahkan recall per topologi (topology_type), dihitung dari prediksi out-of-fold
#    gabungan yang sama yang dipakai untuk confusion matrix - tidak perlu training ulang.

import os, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')

DATA_DIR = '/media/dzaky/Data/TESISASLI/code/ahp-cl-iflipper-sdn-main/sdn-all-data/data'
OUTPUT_DIR = '/media/dzaky/Data/TESISASLI/code/ahp-cl-iflipper-sdn-main/sdn-all-data/results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    'A': os.path.join(DATA_DIR, 'dataset_A_ahp.csv'),
    'B': os.path.join(DATA_DIR, 'dataset_B_ground_truth.csv'),
}

RANDOM_STATE = 42
N_ESTIMATORS = 100
N_SPLITS = 5
N_JOBS = -1
STD_DDOF = 1

FEATURE_COLS = [
    'throughput_mbps', 'latency_ms', 'packet_loss_percent',
    'jitter_ms', 'cpu_usage_percent', 'memory_usage_mb',
    'flow_setup_time_ms', 'nodes'
]
LABEL_COL = 'best_controller_label'
TOPOLOGY_COL = 'topology_type'


def make_models():
    """Pipeline baru tiap pemanggilan sehingga scaler di-fit hanya pada data latih per fold."""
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


def preprocess(df, le):
    """Hanya ekstraksi fitur mentah + label. Scaling dipindah ke dalam Pipeline (fit per-fold)."""
    X = df[FEATURE_COLS].fillna(0).values
    y = le.transform(df[LABEL_COL])
    return X, y


def run_cv(model_name, X, y, n_classes):
    """Return pooled out-of-fold predictions and per-fold per-class F1.
    Pipeline baru dibuat tiap fold (scaler + model fresh), bukan hanya clone parameter model."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=False)
    pred_all = np.empty_like(y)
    f1_folds = []                                   # shape (n_folds, n_classes)
    for tr, te in cv.split(X, y):
        pipe = make_models()[model_name]
        pipe.fit(X[tr], y[tr])
        p = pipe.predict(X[te])
        pred_all[te] = p
        f1_folds.append(f1_score(y[te], p, labels=list(range(n_classes)),
                                 average=None, zero_division=0))
    return pred_all, np.array(f1_folds)


def recall_per_topology(df, y_true, y_pred, classes):
    """Recall per topologi dari prediksi out-of-fold gabungan (sama seperti confusion matrix).
    Didefinisikan sebagai akurasi (micro-recall) dalam subset baris berdasarkan topology_type,
    plus recall per kelas jika sampel kelas tersebut tersedia dalam topologi tsb."""
    rows = []
    topologies = sorted(df[TOPOLOGY_COL].unique())
    for topo in topologies:
        mask = (df[TOPOLOGY_COL] == topo).values
        n = int(mask.sum())
        if n == 0:
            continue
        overall_recall = recall_score(y_true[mask], y_pred[mask], average='micro', zero_division=0)
        row = {'topology': topo, 'n_samples': n, 'overall_recall': round(float(overall_recall), 4)}
        for i, c in enumerate(classes):
            cls_mask = mask & (y_true == i)
            n_cls = int(cls_mask.sum())
            if n_cls == 0:
                row[f'recall_{c}'] = np.nan
                row[f'support_{c}'] = 0
                continue
            row[f'recall_{c}'] = round(float((y_pred[cls_mask] == i).mean()), 4)
            row[f'support_{c}'] = n_cls
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = {k: pd.read_csv(v) for k, v in DATASETS.items()}
    le = LabelEncoder().fit(df['A'][LABEL_COL])
    classes = list(le.classes_)
    k = len(classes)
    print("Kelas:", classes)

    cm_rows, f1_rows, topo_rows = [], [], []
    for model_name in make_models():
        for ds in ['A', 'B']:
            X, y = preprocess(df[ds], le)
            pred, f1_folds = run_cv(model_name, X, y, k)

            # --- confusion matrix (gabungan prediksi out-of-fold dari 5 fold)
            cm = confusion_matrix(y, pred, labels=list(range(k)))
            cm_df = pd.DataFrame(cm, index=[f'true_{c}' for c in classes],
                                 columns=[f'pred_{c}' for c in classes])
            cm_df.insert(0, 'dataset', ds)
            cm_df.insert(0, 'model', model_name)
            cm_rows.append(cm_df.reset_index().rename(columns={'index': 'actual'}))

            # --- F1 per kelas: pooled + rata-rata per fold
            prec, rec, f1_pool, support = precision_recall_fscore_support(
                y, pred, labels=list(range(k)), zero_division=0)
            for i, c in enumerate(classes):
                f1_rows.append({
                    'model': model_name, 'dataset': ds, 'class': c,
                    'support': int(support[i]),
                    'precision_pooled': round(prec[i], 4),
                    'recall_pooled': round(rec[i], 4),
                    'f1_pooled': round(f1_pool[i], 4),
                    'f1_fold_mean': round(f1_folds[:, i].mean(), 4),
                    'f1_fold_sd': round(f1_folds[:, i].std(ddof=STD_DDOF), 4),
                })

            # --- recall per topologi, dari prediksi out-of-fold yang sama
            topo_df = recall_per_topology(df[ds], y, pred, classes)
            topo_df.insert(0, 'dataset', ds)
            topo_df.insert(0, 'model', model_name)
            topo_rows.append(topo_df)

            print(f"\n[{model_name} | Dataset {ds}]")
            print(cm_df.drop(columns=['model', 'dataset']).to_string())
            print(pd.DataFrame(f1_rows[-k:]).drop(columns=['model', 'dataset']).to_string(index=False))
            print(f"\nRecall per topologi ({model_name} | Dataset {ds}):")
            print(topo_df.drop(columns=['model', 'dataset']).to_string(index=False))

    cm_all = pd.concat(cm_rows, ignore_index=True)
    f1_all = pd.DataFrame(f1_rows)
    topo_all = pd.concat(topo_rows, ignore_index=True)
    cm_all.to_csv(os.path.join(OUTPUT_DIR, '04_confusion_matrices.csv'), index=False)
    f1_all.to_csv(os.path.join(OUTPUT_DIR, '04_f1_per_class.csv'), index=False)
    topo_all.to_csv(os.path.join(OUTPUT_DIR, '04_recall_per_topology.csv'), index=False)

    # --- tabel ringkas A vs B untuk Bab 4 (F1 rata-rata per fold)
    pv = f1_all.pivot_table(index=['model', 'class'], columns='dataset',
                            values=['f1_fold_mean', 'support']).round(4)
    pv.to_csv(os.path.join(OUTPUT_DIR, '04_f1_per_class_A_vs_B.csv'))
    print("\nRingkasan A vs B:\n", pv.to_string())

    # --- ringkasan recall per topologi A vs B (overall_recall saja, untuk Bab 4)
    pv_topo = topo_all.pivot_table(index=['model', 'topology'], columns='dataset',
                                   values=['overall_recall', 'n_samples']).round(4)
    pv_topo.to_csv(os.path.join(OUTPUT_DIR, '04_recall_per_topology_A_vs_B.csv'))
    print("\nRingkasan recall per topologi A vs B:\n", pv_topo.to_string())

    # --- gambar confusion matrix (opsional, butuh matplotlib)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for model_name in make_models():
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
            for ax, ds in zip(axes, ['A', 'B']):
                sub = cm_all[(cm_all.model == model_name) & (cm_all.dataset == ds)]
                mat = sub[[f'pred_{c}' for c in classes]].values
                ax.imshow(mat, cmap='Blues')
                ax.set_xticks(range(k)); ax.set_xticklabels(classes, rotation=30)
                ax.set_yticks(range(k)); ax.set_yticklabels(classes)
                ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual')
                ax.set_title(f'{model_name} - Dataset {ds}')
                for i in range(k):
                    for j in range(k):
                        ax.text(j, i, mat[i, j], ha='center', va='center',
                                color='white' if mat[i, j] > mat.max() / 2 else 'black')
            plt.tight_layout()
            fname = f"04_cm_{model_name.replace(' ', '_')}.png"
            plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=200)
            plt.close()
    except ImportError:
        print("matplotlib tidak ada; gambar dilewati (CSV tetap dibuat).")


if __name__ == '__main__':
    main()
