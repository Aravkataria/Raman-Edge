"""
TMLR Architectural & Multi-Seed Ablation Suite:
1. Multi-seed stability check (seeds 42, 43, 44, 45, 46) for TinyRamanCNN.
2. Architectural ablation comparing Spatial Flattening (32x22 -> 64) vs.
   Global Average Pooling (GAP: 32 -> 64) under clean and drifted spectra (0, +-5, +-10 cm^-1).
Outputs:
- results/tmlr_ablations.csv
"""

import os
import sys
import copy
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model import TinyRamanCNN, count_parameters
from src.dataset import RamanDataset, PhysicsSpectralAugmentor
from src.preprocessing import preprocess_batch
from scripts.evaluate_drift_sweep import apply_subbin_shift

DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


class TinyRamanCNN_GAP(nn.Module):
    """Ablation variant replacing 32x22 spatial flatten with Global Average Pooling."""

    def __init__(self, in_features: int = 1392, num_classes: int = 63):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2, stride=2)

        self.conv2 = nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2, stride=2)

        self.conv3 = nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2)
        self.relu3 = nn.ReLU()

        self.fc1 = nn.Linear(32, 64)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = x.mean(dim=2)  # Global Average Pooling over 22 spatial bins
        x = self.dropout(self.relu4(self.fc1(x)))
        return self.fc2(x)


def train_model(model_cls, X_train, y_train, num_classes, seed=42, epochs=50, batch_size=32, lr=0.001):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = RamanDataset(X_train, y_train, augmentor=PhysicsSpectralAugmentor())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = model_cls(in_features=X_train.shape[1], num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        tot = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            out = model(bx)
            loss = crit(out, by)
            loss.backward()
            opt.step()
            tot += loss.item() * len(by)
        avg = tot / len(ds)
        if avg < best_loss:
            best_loss = avg
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, device


def eval_logits(model, device, X):
    with torch.no_grad():
        t_in = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
        return model(t_in).cpu().numpy()


def run_ablations():
    train_data = np.load(os.path.join(DATA_PROC, "train_preprocessed.npz"))
    test_data = np.load(os.path.join(DATA_PROC, "test_preprocessed.npz"))
    X_train, y_train = train_data["spectra"], train_data["labels"]
    X_test, y_test = test_data["spectra"], test_data["labels"]
    classes = list(train_data["classes"])
    num_classes = len(classes)

    with open(os.path.join(DATA_RAW, "holdouttest_raw.pkl"), "rb") as f:
        df_raw = pickle.load(f)
    cols = [c for c in df_raw.columns if c != "class"]
    X_raw_test = df_raw[cols].values.astype(np.float32)

    # Precompute shifted test sets
    shifts = [-10.0, -5.0, 0.0, 5.0, 10.0]
    shifted_sets = {}
    for sh in shifts:
        shifted_sets[sh] = X_test if abs(sh) < 1e-6 else preprocess_batch(apply_subbin_shift(X_raw_test, shift_cm=sh))

    rows = []
    seeds = [42, 43, 44, 45, 46]
    print("=" * 80)
    print("1. MULTI-SEED & ARCHITECTURAL ABLATION (SPATIAL FLATTEN vs. GAP)")
    print("=" * 80)

    for arch_name, cls in [("TinyRamanCNN (Flatten 32x22)", TinyRamanCNN), ("TinyRamanCNN-GAP (GlobalAvgPool)", TinyRamanCNN_GAP)]:
        n_params = count_parameters(cls(in_features=1392, num_classes=num_classes))
        for s in seeds:
            t0 = time.time()
            model, device = train_model(cls, X_train, y_train, num_classes=num_classes, seed=s)
            dt = time.time() - t0
            rec = {"Architecture": arch_name, "Params": n_params, "Seed": s, "Train_Time_s": round(dt, 1)}
            for sh in shifts:
                logits = eval_logits(model, device, shifted_sets[sh])
                preds = np.argmax(logits, axis=1)
                acc = accuracy_score(y_test, preds) * 100.0
                rec[f"Acc_Shift_{sh:+.0f}"] = round(acc, 2)
                if abs(sh) < 1e-6:
                    f1 = f1_score(y_test, preds, average="macro", zero_division=0) * 100.0
                    top3 = np.argsort(logits, axis=1)[:, -3:]
                    t3_acc = np.mean([y_test[i] in top3[i] for i in range(len(y_test))]) * 100.0
                    rec["Top3_Clean"] = round(t3_acc, 2)
                    rec["MacroF1_Clean"] = round(f1, 2)
            rows.append(rec)
            print(f"{arch_name:<32} | Seed {s} | Clean={rec['Acc_Shift_+0']:.2f}% (Top3={rec['Top3_Clean']:.2f}%) | -10={rec['Acc_Shift_-10']:.2f}% | +10={rec['Acc_Shift_+10']:.2f}%")

    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "tmlr_ablations.csv")
    df_out.to_csv(out_csv, index=False)

    print("\n=== AGGREGATE SUMMARY (5 SEEDS: MEAN +- STD) ===")
    for arch_name in df_out["Architecture"].unique():
        sub = df_out[df_out["Architecture"] == arch_name]
        print(f"\n{arch_name} ({int(sub['Params'].iloc[0]):,} params):")
        for col in ["Acc_Shift_+0", "Top3_Clean", "MacroF1_Clean", "Acc_Shift_-10", "Acc_Shift_-5", "Acc_Shift_+5", "Acc_Shift_+10"]:
            print(f"  {col:<15}: {sub[col].mean():.2f}% +- {sub[col].std():.2f}%")
    print(f"\n[SAVED] {out_csv}")


if __name__ == "__main__":
    run_ablations()
