"""
Evaluates the Tiny 1D-CNN across true 5-Fold Stratified Cross-Validation on the 849 training spectra.
A fresh TinyRamanCNN model is initialized and trained from scratch on each fold's training split (with physics-grounded augmentation)
and evaluated strictly on the unaugmented out-of-fold validation split. Zero leakage.
Logs results and updates results/baselines_5fold_cv.csv.
"""

import os
import sys
import subprocess
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model import TinyRamanCNN
from src.dataset import RamanDataset, PhysicsSpectralAugmentor

DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_git_commit():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BASE_DIR,
            stderr=subprocess.DEVNULL
        ).decode().strip()
        return commit
    except Exception:
        return "unknown"


def evaluate_cnn_cv(epochs: int = 40, batch_size: int = 32, lr: float = 0.001, seed: int = 42):
    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_npz = os.path.join(DATA_PROC, "train_preprocessed.npz")
    data = np.load(train_npz)
    X = data["spectra"]
    y = data["labels"]
    num_classes = len(np.unique(y))
    in_features = X.shape[1]
    git_hash = get_git_commit()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s = [], []

    print("=" * 80)
    print("TRUE 5-FOLD STRATIFIED CROSS-VALIDATION: TINY 1D-CNN (RETRAINED PER FOLD)")
    print(f"Device: {device} | Total Training Spectra: {len(X)} across {num_classes} classes")
    print(f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}, weight_decay=1e-4")
    print("=" * 80)

    t0_all = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        # Training set gets physics-grounded augmentation; validation set is strictly unaugmented
        train_ds = RamanDataset(X_tr, y_tr, augmentor=PhysicsSpectralAugmentor())
        val_ds = RamanDataset(X_va, y_va, augmentor=None)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # Fresh model instance initialized from scratch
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

        # Evaluate on the unaugmented validation fold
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
        accs.append(acc)
        f1s.append(f1)
        fold_time = time.time() - t0_fold
        print(f"Fold {fold_idx + 1}/5 | Val Accuracy: {acc*100:6.2f}% | Val Macro F1: {f1*100:6.2f}% | Time: {fold_time:.1f}s")

    total_time = time.time() - t0_all
    mean_acc = float(np.mean(accs)) * 100.0
    std_acc = float(np.std(accs)) * 100.0
    mean_f1 = float(np.mean(f1s)) * 100.0
    std_f1 = float(np.std(f1s)) * 100.0

    print("-" * 80)
    print(f"Tiny 1D-CNN (Proposed) True CV Mean Accuracy : {mean_acc:6.2f}% +- {std_acc:4.2f}%")
    print(f"Tiny 1D-CNN (Proposed) True CV Mean Macro F1  : {mean_f1:6.2f}% +- {std_f1:4.2f}%")
    print(f"Total CV Runtime: {total_time:.1f}s")
    print("=" * 80)

    # Append / update results/baselines_5fold_cv.csv
    csv_path = os.path.join(RESULTS_DIR, "baselines_5fold_cv.csv")
    df = pd.read_csv(csv_path)

    # Remove previous entry if exists
    df = df[df["Model"] != "Tiny 1D-CNN (Proposed)"]

    new_row = {
        "Git_Commit": git_hash,
        "Model": "Tiny 1D-CNN (Proposed)",
        "CV_Folds": 5,
        "Mean_Accuracy": round(mean_acc, 2),
        "Std_Accuracy": round(std_acc, 2),
        "Mean_Macro_F1": round(mean_f1, 2),
        "Std_Macro_F1": round(std_f1, 2),
        "Fold1_Acc": round(accs[0] * 100, 2),
        "Fold2_Acc": round(accs[1] * 100, 2),
        "Fold3_Acc": round(accs[2] * 100, 2),
        "Fold4_Acc": round(accs[3] * 100, 2),
        "Fold5_Acc": round(accs[4] * 100, 2),
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] Updated results with genuine Tiny 1D-CNN CV -> {csv_path}")
    return df


if __name__ == "__main__":
    evaluate_cnn_cv()
