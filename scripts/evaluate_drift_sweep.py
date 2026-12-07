"""
Empirical Evaluation of Wavenumber Drift Resilience:
Tests shifts of [-10, -5, -2, -1, 0, +1, +2, +5, +10] cm^-1 across:
1. Tiny 1D-CNN (Proposed, INT8/ONNX deployed representation)
2. Linear SVM (C=1.0)
3. RBF-SVM (C=50.0, gamma='scale')
4. Lag-Search SAM (+-5 bins)
5. PLS-DA (35 components)
6. Cosine KNN (k=1)
7. Random Forest (100 trees)

Methodology:
- Continuous linear interpolation on RAW test spectra (no roll/zero-fill artifacts)
- Preprocessing through the unified ModPoly + Despike + SavGol DSP pipeline
- Zero data leakage: models trained strictly on train_preprocessed.npz, evaluated on held-out test spectra
- Saves raw data to results/wavenumber_drift_sweep.csv
"""

import os
import sys
import subprocess
import pickle
import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tiny_raman_cnn.onnx")
os.makedirs(RESULTS_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from src.preprocessing import preprocess_batch
from src.dataset import PhysicsSpectralAugmentor
from scripts.train_baselines_cv import PLS_DA, LagSearchSAM


def build_augmented_training_set(X_train: np.ndarray, y_train: np.ndarray, copies: int = 5, seed: int = 42):
    """Generates deterministic physics-augmented copies matching CNN training conditions."""
    np.random.seed(seed)
    aug = PhysicsSpectralAugmentor()
    X_list = [X_train]
    y_list = [y_train]
    for _ in range(copies):
        X_aug = np.array([aug(spec) for spec in X_train], dtype=np.float32)
        X_list.append(X_aug)
        y_list.append(y_train)
    return np.vstack(X_list), np.concatenate(y_list)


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


def apply_subbin_shift(X_raw: np.ndarray, shift_cm: float, delta_nu: float = 1.0065) -> np.ndarray:
    """Applies continuous sub-bin horizontal shift to raw spectra via linear interpolation."""
    if abs(shift_cm) < 1e-6:
        return X_raw.copy()

    shift_bins = shift_cm / delta_nu
    N = X_raw.shape[1]
    x_orig = np.arange(N, dtype=np.float32)
    x_shifted = x_orig - shift_bins

    X_out = np.zeros_like(X_raw)
    for i in range(len(X_raw)):
        X_out[i] = np.interp(x_shifted, x_orig, X_raw[i], left=X_raw[i, 0], right=X_raw[i, -1])
    return X_out


def run_drift_sweep():
    git_hash = get_git_commit()
    shifts_cm = [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0]

    # 1. Load Preprocessed Training Data to fit baselines
    train_data = np.load(os.path.join(DATA_PROC, "train_preprocessed.npz"))
    X_train = train_data["spectra"]
    y_train = train_data["labels"]
    classes = list(train_data["classes"])
    num_classes = len(classes)

    print("=" * 80)
    print("FITTING BASELINE MODELS ON TRAINING DATA (N = 849)")
    print("=" * 80)
    models = {
        "Linear SVM (C=1.0)": SVC(kernel="linear", C=1.0, random_state=42),
        "RBF-SVM (C=50.0)": SVC(kernel="rbf", C=50.0, gamma="scale", random_state=42),
        "Lag-Search SAM (+-5 bins)": LagSearchSAM(max_lag=5),
        "PLS-DA (35 components)": PLS_DA(n_components=35),
        "Cosine KNN (k=1)": KNeighborsClassifier(n_neighbors=1, metric="cosine"),
        "Random Forest (100 trees)": RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=42),
    }

    for name, m in models.items():
        print(f"  Fitting {name} ...")
        m.fit(X_train, y_train)

    X_train_aug, y_train_aug = build_augmented_training_set(X_train, y_train, copies=5, seed=42)
    aug_models = {
        "Linear SVM (Aug, C=1.0)": SVC(kernel="linear", C=1.0, random_state=42),
        "RBF-SVM (Aug, C=50.0)": SVC(kernel="rbf", C=50.0, gamma="scale", random_state=42),
    }
    for name, m in aug_models.items():
        print(f"  Fitting {name} on {len(X_train_aug)} augmented spectra ...")
        m.fit(X_train_aug, y_train_aug)
    models.update(aug_models)

    # Load ONNX CNN Session
    cnn_session = ort.InferenceSession(MODEL_PATH)
    print("  Loaded Tiny 1D-CNN ONNX model session.")

    # 2. Load Raw Held-out Test Data
    raw_test_path = os.path.join(DATA_RAW, "holdouttest_raw.pkl")
    with open(raw_test_path, "rb") as f:
        df_test_raw = pickle.load(f)

    spectral_cols = [c for c in df_test_raw.columns if c != "class"]
    X_test_raw = df_test_raw[spectral_cols].values.astype(np.float32)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_test = np.array([class_to_idx[c] for c in df_test_raw["class"]], dtype=np.int64)

    print("\n" + "=" * 80)
    print(f"RUNNING WAVENUMBER DRIFT SWEEP ON HELD-OUT TEST DATA (N = {len(y_test)})")
    print(f"Tested Shifts (cm^-1): {shifts_cm}")
    print("=" * 80)

    sweep_records = []
    clean_preds_dict = {"True_Class_ID": y_test}

    for shift in shifts_cm:
        print(f"\nEvaluating Shift: {shift:+5.1f} cm^-1 ...")
        # Shift in raw domain
        X_shifted_raw = apply_subbin_shift(X_test_raw, shift_cm=shift)
        # Preprocess through the verified DSP pipeline
        X_shifted_proc = preprocess_batch(X_shifted_raw)

        # 1. Tiny 1D-CNN
        cnn_in = X_shifted_proc[:, np.newaxis, :].astype(np.float32)
        cnn_logits = cnn_session.run(["class_logits"], {"raman_spectrum": cnn_in})[0]
        cnn_preds = np.argmax(cnn_logits, axis=1)
        if abs(shift) < 1e-6:
            clean_preds_dict["Tiny 1D-CNN (Float32 ONNX)"] = cnn_preds
        cnn_acc = float(accuracy_score(y_test, cnn_preds)) * 100.0
        cnn_f1 = float(f1_score(y_test, cnn_preds, average="macro", zero_division=0)) * 100.0
        print(f"  {'Tiny 1D-CNN (Proposed)':<28} | Acc: {cnn_acc:6.2f}% | F1: {cnn_f1:6.2f}%")

        sweep_records.append({
            "Git_Commit": git_hash,
            "Shift_cm": shift,
            "Model": "Tiny 1D-CNN (Proposed)",
            "Accuracy": round(cnn_acc, 2),
            "Macro_F1": round(cnn_f1, 2)
        })

        # 2. Classical Baselines
        for name, m in models.items():
            preds = m.predict(X_shifted_proc)
            if abs(shift) < 1e-6:
                clean_preds_dict[name] = preds
            acc = float(accuracy_score(y_test, preds)) * 100.0
            f1 = float(f1_score(y_test, preds, average="macro", zero_division=0)) * 100.0
            print(f"  {name:<28} | Acc: {acc:6.2f}% | F1: {f1:6.2f}%")

            sweep_records.append({
                "Git_Commit": git_hash,
                "Shift_cm": shift,
                "Model": name,
                "Accuracy": round(acc, 2),
                "Macro_F1": round(f1, 2)
            })

    df_out = pd.DataFrame(sweep_records)
    out_csv = os.path.join(RESULTS_DIR, "wavenumber_drift_sweep.csv")
    df_out.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"[SAVED] Wavenumber drift sweep results -> {out_csv}")

    preds_csv = os.path.join(RESULTS_DIR, "held_out_baseline_predictions.csv")
    pd.DataFrame(clean_preds_dict).to_csv(preds_csv, index=False)
    print(f"[SAVED] Unshifted held-out baseline predictions -> {preds_csv}")
    print("=" * 80)
    return df_out


if __name__ == "__main__":
    run_drift_sweep()
