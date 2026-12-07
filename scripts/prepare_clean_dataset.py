"""
Curates the strictly separated Raman train and holdout-test datasets:
1. Loads raw training set (849 spectra across 63 classes from fullsup_raw.pkl).
2. Loads raw held-out test set (150 spectra across 63 classes from holdouttest_raw.pkl).
3. Applies our bit-exact DSP chemometric pipeline (Whitaker-Hayes Despike, ModPoly Baseline, Savitzky-Golay, Min-Max).
4. Maintains 100% strict separation: no cross-set deduplication or leakage.
5. Saves clean preprocessed NPZ files and metadata distribution CSV.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.preprocessing import preprocess_batch

DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(DATA_PROC, exist_ok=True)


def build_clean_datasets():
    raw_train_path = os.path.join(DATA_RAW, "fullsup_raw.pkl")
    raw_test_path = os.path.join(DATA_RAW, "holdouttest_raw.pkl")

    if not os.path.exists(raw_train_path) or not os.path.exists(raw_test_path):
        raise FileNotFoundError("Raw pickle files not found in data/raw/. Please run scripts/download_data.py first.")

    with open(raw_train_path, "rb") as f:
        df_train = pickle.load(f)
    with open(raw_test_path, "rb") as f:
        df_test = pickle.load(f)

    spectral_cols = [c for c in df_train.columns if c != "class"]
    num_bins = len(spectral_cols)
    wavenumbers = np.linspace(200.0, 1600.0, num_bins, dtype=np.float32)
    delta_nu = float(wavenumbers[1] - wavenumbers[0])

    print("=" * 80)
    print("STRICTLY SEPARATED PREPROCESSING & CURATION PIPELINE")
    print("=" * 80)
    print(f"Raw Training spectra : {len(df_train)} across {df_train['class'].nunique()} classes")
    print(f"Raw Held-out test    : {len(df_test)} across {df_test['class'].nunique()} classes")
    print(f"Detector Bins (Channels): {num_bins} ({wavenumbers[0]:.1f} to {wavenumbers[-1]:.1f} cm^-1, delta_nu={delta_nu:.4f} cm^-1/bin)")

    # Unified alphabetized class index mapping
    all_classes = sorted(list(set(df_train["class"].unique()) | set(df_test["class"].unique())))
    class_to_idx = {c: i for i, c in enumerate(all_classes)}
    idx_to_class = {i: c for i, c in enumerate(all_classes)}
    num_classes = len(all_classes)
    print(f"Total Unique Classes : {num_classes}")

    # Extract raw float arrays
    X_train_raw = df_train[spectral_cols].values.astype(np.float32)
    y_train = np.array([class_to_idx[c] for c in df_train["class"]], dtype=np.int64)

    X_test_raw = df_test[spectral_cols].values.astype(np.float32)
    y_test = np.array([class_to_idx[c] for c in df_test["class"]], dtype=np.int64)

    # Preprocess both sets through the verified DSP pipeline
    print("\n[DSP] Preprocessing training spectra with ModPoly + Despike + SavGol...")
    X_train_proc = preprocess_batch(X_train_raw)
    print(f"[DSP] Completed {len(X_train_proc)} training spectra. Value range: [{X_train_proc.min():.4f}, {X_train_proc.max():.4f}]")

    print("\n[DSP] Preprocessing held-out test spectra with ModPoly + Despike + SavGol...")
    X_test_proc = preprocess_batch(X_test_raw)
    print(f"[DSP] Completed {len(X_test_proc)} test spectra. Value range: [{X_test_proc.min():.4f}, {X_test_proc.max():.4f}]")

    # Save disjoint NPZ archives
    train_npz = os.path.join(DATA_PROC, "train_preprocessed.npz")
    np.savez_compressed(
        train_npz,
        spectra=X_train_proc,
        labels=y_train,
        classes=np.array(all_classes),
        wavenumbers=wavenumbers,
        delta_nu=delta_nu
    )
    print(f"\n[SAVED] Training set -> {train_npz} ({os.path.getsize(train_npz):,} bytes)")

    test_npz = os.path.join(DATA_PROC, "test_preprocessed.npz")
    np.savez_compressed(
        test_npz,
        spectra=X_test_proc,
        labels=y_test,
        classes=np.array(all_classes),
        wavenumbers=wavenumbers,
        delta_nu=delta_nu
    )
    print(f"[SAVED] Held-out test set -> {test_npz} ({os.path.getsize(test_npz):,} bytes)")

    # Save summary metadata table
    train_counts = df_train["class"].value_counts().to_dict()
    test_counts = df_test["class"].value_counts().to_dict()

    meta_rows = []
    for c in all_classes:
        meta_rows.append({
            "Class_Index": class_to_idx[c],
            "Chemical_Class": c,
            "Train_Samples": train_counts.get(c, 0),
            "Test_Samples": test_counts.get(c, 0),
            "Total_Samples": train_counts.get(c, 0) + test_counts.get(c, 0)
        })
    meta_df = pd.DataFrame(meta_rows)
    meta_csv = os.path.join(DATA_PROC, "dataset_distribution.csv")
    meta_df.to_csv(meta_csv, index=False)
    print(f"[SAVED] Dataset distribution metadata -> {meta_csv}")
    print("=" * 80)

    return train_npz, test_npz


if __name__ == "__main__":
    build_clean_datasets()
