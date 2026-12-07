"""
Empirical Evaluation of Environmental Shot Noise & Low-Light Robustness:
Injects Poisson photon shot noise + Gaussian detector read noise into RAW test spectra:
- Peak photon count levels: [20000, 10000, 5000, 2000, 1000, 500, 200, 100] photons
- Measures empirical Signal-to-Noise Ratio (SNR in dB)
- Preprocesses through verified ModPoly + Despiking + SavGol pipeline
- Evaluates:
  1. Tiny 1D-CNN (Proposed, ONNX representation)
  2. Linear SVM (C=1.0)
  3. RBF-SVM (C=50.0)
  4. Lag-Search SAM (+-5 bins)
  5. PLS-DA (35 components)
  6. Cosine KNN (k=1)
  7. Random Forest (100 trees)
- Saves results directly to results/shot_noise_robustness_sweep.csv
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
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tiny_raman_cnn.onnx")
os.makedirs(RESULTS_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from src.preprocessing import preprocess_batch
from scripts.train_baselines_cv import PLS_DA, LagSearchSAM
from scripts.evaluate_drift_sweep import build_augmented_training_set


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


def inject_photodiode_noise(
    X_raw: np.ndarray,
    n_photons_peak: float,
    read_noise_sigma: float = 0.015,
    seed: int = 42
) -> tuple[np.ndarray, float]:
    """
    Simulates physical spectrometer detector noise on raw spectra:
    1. Poisson shot noise: variance proportional to photon count
    2. Zero-mean Gaussian readout noise
    Returns noisy spectra and empirical SNR in dB.
    """
    rng = np.random.default_rng(seed)
    X_noisy = np.zeros_like(X_raw)
    snr_list = []

    for i in range(len(X_raw)):
        signal = X_raw[i]
        # Normalize peak to 1 for photon scaling
        sig_max = np.max(signal)
        if sig_max > 1e-8:
            norm_sig = np.maximum(signal / sig_max, 0.0)
            # Poisson arrival
            counts = norm_sig * n_photons_peak
            poisson_counts = rng.poisson(counts).astype(np.float32)
            shot_noisy = (poisson_counts / n_photons_peak) * sig_max
        else:
            shot_noisy = signal.copy()

        # Gaussian detector read noise
        read_noise = rng.normal(0, read_noise_sigma * sig_max, size=len(signal)).astype(np.float32)
        noisy = np.maximum(shot_noisy + read_noise, 0.0)
        X_noisy[i] = noisy

        # Compute empirical SNR
        noise_diff = noisy - signal
        p_sig = np.var(signal)
        p_noise = np.var(noise_diff)
        if p_noise > 1e-12:
            snr_db = 10.0 * np.log10(p_sig / p_noise)
            snr_list.append(snr_db)

    mean_snr_db = float(np.mean(snr_list)) if snr_list else 0.0
    return X_noisy, mean_snr_db


def run_noise_sweep():
    git_hash = get_git_commit()
    photon_levels = [20000, 10000, 5000, 2000, 1000, 500, 200, 100]

    # 1. Load Preprocessed Training Data to fit baselines
    train_data = np.load(os.path.join(DATA_PROC, "train_preprocessed.npz"))
    X_train = train_data["spectra"]
    y_train = train_data["labels"]
    classes = list(train_data["classes"])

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
    print(f"RUNNING SHOT NOISE & SNR SWEEP ON HELD-OUT TEST DATA (N = {len(y_test)})")
    print(f"Tested Peak Photons: {photon_levels}")
    print("=" * 80)

    sweep_records = []

    for photons in photon_levels:
        # Inject photodiode noise into raw spectra
        X_noisy_raw, snr_db = inject_photodiode_noise(X_test_raw, n_photons_peak=photons, seed=42)
        # Preprocess through the verified DSP pipeline (ModPoly + Despike + SavGol)
        X_noisy_proc = preprocess_batch(X_noisy_raw)

        print(f"\nEvaluating Photons: {photons:5d} | Measured SNR: {snr_db:5.1f} dB ...")

        # 1. Tiny 1D-CNN
        cnn_in = X_noisy_proc[:, np.newaxis, :].astype(np.float32)
        cnn_logits = cnn_session.run(["class_logits"], {"raman_spectrum": cnn_in})[0]
        cnn_preds = np.argmax(cnn_logits, axis=1)
        cnn_acc = float(accuracy_score(y_test, cnn_preds)) * 100.0
        cnn_f1 = float(f1_score(y_test, cnn_preds, average="macro", zero_division=0)) * 100.0
        print(f"  {'Tiny 1D-CNN (Proposed)':<28} | Acc: {cnn_acc:6.2f}% | F1: {cnn_f1:6.2f}%")

        # Compute theoretical Poisson peak SNR and empirical SNR
        poisson_snr_db = float(10.0 * np.log10(photons))
        sweep_records.append({
            "Git_Commit": git_hash,
            "Photons_Peak": photons,
            "Poisson_SNR_dB": round(poisson_snr_db, 2),
            "Empirical_SNR_dB": round(snr_db, 2),
            "Model": "Tiny 1D-CNN (Proposed)",
            "Accuracy": round(cnn_acc, 2),
            "Macro_F1": round(cnn_f1, 2)
        })

        # 2. Classical Baselines
        for name, m in models.items():
            preds = m.predict(X_noisy_proc)
            acc = float(accuracy_score(y_test, preds)) * 100.0
            f1 = float(f1_score(y_test, preds, average="macro", zero_division=0)) * 100.0
            print(f"  {name:<28} | Acc: {acc:6.2f}% | F1: {f1:6.2f}%")

            sweep_records.append({
                "Git_Commit": git_hash,
                "Photons_Peak": photons,
                "Poisson_SNR_dB": round(poisson_snr_db, 2),
                "Empirical_SNR_dB": round(snr_db, 2),
                "Model": name,
                "Accuracy": round(acc, 2),
                "Macro_F1": round(f1, 2)
            })

    df_out = pd.DataFrame(sweep_records)
    out_csv = os.path.join(RESULTS_DIR, "shot_noise_robustness_sweep.csv")
    df_out.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"[SAVED] Shot noise robustness sweep results -> {out_csv}")
    print("=" * 80)
    return df_out


if __name__ == "__main__":
    run_noise_sweep()
