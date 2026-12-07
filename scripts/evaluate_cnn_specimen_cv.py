#!/usr/bin/env python3
"""
evaluate_cnn_specimen_cv.py
Runs strict Specimen-Grouped 5-Fold Cross-Validation (StratifiedGroupKFold)
for the proposed Tiny 1D-CNN (retrained from scratch per fold).
Appends/updates results in results/baselines_specimen_grouped_5fold_cv.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from scipy.cluster.hierarchy import linkage, fcluster

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model import TinyRamanCNN
from src.dataset import RamanDataset, PhysicsSpectralAugmentor

DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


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


def run_cnn_specimen_cv(epochs=40, batch_size=32, lr=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_npz = os.path.join(DATA_PROC, "train_preprocessed.npz")
    test_npz = os.path.join(DATA_PROC, "test_preprocessed.npz")

    train_data = np.load(train_npz)
    test_data = np.load(test_npz)

    X_all = np.vstack([train_data["spectra"], test_data["spectra"]])
    y_all = np.concatenate([train_data["labels"], test_data["labels"]])
    classes = list(train_data["classes"])
    num_classes = len(classes)
    in_features = X_all.shape[1]

    print("=" * 80)
    print("SPECIMEN-GROUPED 5-FOLD CV: TINY 1D-CNN (PROPOSED)")
    print(f"Device: {device} | Total Spectra: {len(X_all)} across {num_classes} classes")
    print(f"Training from scratch per fold: epochs={epochs}, batch_size={batch_size}, lr={lr}")
    print("=" * 80)

    groups, num_groups = build_specimen_clusters(X_all, y_all, classes, r_threshold=0.98)
    print(f"[GROUPING] Discovered {num_groups} unique physical specimen clusters.")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    fold_accs = []
    fold_f1s = []
    t0_all = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_all, y_all, groups=groups)):
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_va, y_va = X_all[val_idx], y_all[val_idx]

        train_ds = RamanDataset(X_tr, y_tr, augmentor=PhysicsSpectralAugmentor())
        val_ds = RamanDataset(X_va, y_va, augmentor=None)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = TinyRamanCNN(in_features=in_features, num_classes=num_classes).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        t0_fold = time.time()
        for epoch in range(epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                out = model(bx)
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                targets.extend(by.numpy())

        acc = float(accuracy_score(targets, preds))
        f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
        fold_accs.append(acc)
        fold_f1s.append(f1)
        fold_time = time.time() - t0_fold
        print(f"Fold {fold_idx + 1}/5 | Val Acc: {acc*100:6.2f}% | Val Macro F1: {f1*100:6.2f}% | Time: {fold_time:.1f}s")

    total_time = time.time() - t0_all
    mean_acc = float(np.mean(fold_accs)) * 100.0
    std_acc = float(np.std(fold_accs)) * 100.0
    mean_f1 = float(np.mean(fold_f1s)) * 100.0
    std_f1 = float(np.std(fold_f1s)) * 100.0

    print("-" * 80)
    print(f"Tiny 1D-CNN (Proposed) Specimen-Grouped Mean Acc : {mean_acc:6.2f}% +- {std_acc:4.2f}%")
    print(f"Tiny 1D-CNN (Proposed) Specimen-Grouped Macro F1 : {mean_f1:6.2f}% +- {std_f1:4.2f}%")
    print(f"Total Runtime: {total_time:.1f}s")
    print("=" * 80)

    # Append / update results/baselines_specimen_grouped_5fold_cv.csv
    csv_path = os.path.join(RESULTS_DIR, "baselines_specimen_grouped_5fold_cv.csv")
    df = pd.read_csv(csv_path)

    # Remove previous entry if exists
    df = df[df["Model"] != "Tiny 1D-CNN (Proposed)"]

    new_row = {
        "Model": "Tiny 1D-CNN (Proposed)",
        "Grouping_Strategy": "Specimen_Clustering_r0.98",
        "Num_Specimen_Clusters": num_groups,
        "Mean_Accuracy_Pct": round(mean_acc, 2),
        "Std_Accuracy_Pct": round(std_acc, 2),
        "Mean_Macro_F1_Pct": round(mean_f1, 2),
        "Std_Macro_F1_Pct": round(std_f1, 2)
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] Appended Tiny 1D-CNN to {csv_path}")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_cnn_specimen_cv()
