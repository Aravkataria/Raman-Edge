#!/usr/bin/env python3
"""
evaluate_specimen_cv.py
Implements strict Specimen-Grouped 5-Fold Cross-Validation (StratifiedGroupKFold).
Clusters within-class spectra by complete linkage (r >= 0.98, distance <= 0.02)
to ensure multiple scans of the same physical mineral specimen are never split
between training and validation partitions.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from scipy.cluster.hierarchy import linkage, fcluster

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

from scripts.train_baselines_cv import PLS_DA, LagSearchSAM


def build_specimen_clusters(X, y, classes, r_threshold=0.98):
    distance_threshold = 1.0 - r_threshold
    groups = np.zeros(len(X), dtype=int)
    clus_id = 0

    for c_idx in range(len(classes)):
        idx = np.where(y == c_idx)[0]
        if len(idx) <= 1:
            if len(idx) == 1:
                groups[idx[0]] = clus_id
                clus_id += 1
            continue

        X_c = X[idx]
        corr_mat = np.corrcoef(X_c)
        dist_mat = np.clip(1.0 - corr_mat, 0.0, 2.0)
        np.fill_diagonal(dist_mat, 0.0)

        condensed = dist_mat[np.triu_indices(len(idx), k=1)]
        Z = linkage(condensed, method="complete")
        clusters = fcluster(Z, t=distance_threshold, criterion="distance")

        for local_idx, clus in enumerate(clusters):
            groups[idx[local_idx]] = clus_id + clus
        clus_id += (clusters.max() + 1)

    return groups, clus_id


def run_specimen_cv():
    train_npz = os.path.join(DATA_PROC, "train_preprocessed.npz")
    test_npz = os.path.join(DATA_PROC, "test_preprocessed.npz")

    train_data = np.load(train_npz)
    test_data = np.load(test_npz)

    X_all = np.vstack([train_data["spectra"], test_data["spectra"]])
    y_all = np.concatenate([train_data["labels"], test_data["labels"]])
    classes = list(train_data["classes"])

    print("=" * 80)
    print("SPECIMEN-GROUPED 5-FOLD CROSS-VALIDATION (ZERO SPECIMEN LEAKAGE)")
    print(f"Total spectra: {len(X_all)} across {len(classes)} classes")
    print("=" * 80)

    groups, num_groups = build_specimen_clusters(X_all, y_all, classes, r_threshold=0.98)
    print(f"[GROUPING] Discovered {num_groups} unique physical specimen clusters.")
    print("Enforcing strict StratifiedGroupKFold: twin specimen scans never cross fold boundary.")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    classifiers = {
        "Linear SVM (C=1.0)": LinearSVC(C=1.0, max_iter=3000, random_state=42),
        "RBF-SVM (C=50.0)": SVC(C=50.0, gamma="scale", random_state=42),
        "Random Forest (100 Trees)": RandomForestClassifier(n_estimators=100, random_state=42),
        "Cosine KNN (k=1)": KNeighborsClassifier(n_neighbors=1, metric="cosine"),
        "Lag-Search SAM (+-5 bins)": LagSearchSAM(max_lag=5),
        "PLS-DA (35 components)": PLS_DA(n_components=35),
    }

    results = []

    for model_name, clf in classifiers.items():
        fold_accs = []
        fold_f1s = []

        for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_all, y_all, groups=groups)):
            X_tr, y_tr = X_all[train_idx], y_all[train_idx]
            X_va, y_va = X_all[val_idx], y_all[val_idx]

            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_va)

            acc = accuracy_score(y_va, preds)
            f1 = f1_score(y_va, preds, average="macro", zero_division=0)
            fold_accs.append(acc)
            fold_f1s.append(f1)

        mean_acc = np.mean(fold_accs) * 100.0
        std_acc = np.std(fold_accs) * 100.0
        mean_f1 = np.mean(fold_f1s) * 100.0
        std_f1 = np.std(fold_f1s) * 100.0

        print(f"{model_name:<28}: Acc = {mean_acc:.2f}% ± {std_acc:.2f}%, Macro F1 = {mean_f1:.2f}% ± {std_f1:.2f}%")

        results.append({
            "Model": model_name,
            "Grouping_Strategy": "Specimen_Clustering_r0.98",
            "Num_Specimen_Clusters": num_groups,
            "Mean_Accuracy_Pct": round(mean_acc, 2),
            "Std_Accuracy_Pct": round(std_acc, 2),
            "Mean_Macro_F1_Pct": round(mean_f1, 2),
            "Std_Macro_F1_Pct": round(std_f1, 2)
        })

    out_csv = os.path.join(RESULTS_DIR, "baselines_specimen_grouped_5fold_cv.csv")
    if os.path.exists(out_csv):
        old_df = pd.read_csv(out_csv)
        cnn_rows = old_df[old_df["Model"].str.contains("Tiny 1D-CNN", na=False)]
        for _, r in cnn_rows.iterrows():
            results.append(r.to_dict())
    df_res = pd.DataFrame(results)
    df_res.to_csv(out_csv, index=False)
    print("=" * 80)
    print(f"[SAVED] Specimen-grouped benchmark results -> {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    run_specimen_cv()
