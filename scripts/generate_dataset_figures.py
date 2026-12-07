"""
Generates publication-quality figures for Section II (Dataset & Split Hygiene):
1. Figure 1 (2x2 Grid): Specimen-matched Train vs. Held-out Test comparison (Quartz and Calcite).
2. Figure 2 (2x1 Overlay): Direct peak alignment overlay demonstrating exact vibrational matching and natural 1-4 cm^-1 scan drift.

Reads directly from:
- data/processed/train_preprocessed.npz
- data/processed/test_preprocessed.npz
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "paper", "figures")
IMAGES_DIR = os.path.join(FIG_DIR, "images")
PDF_DIR = os.path.join(FIG_DIR, "pdf")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

train_path = os.path.join(DATA_PROC, "train_preprocessed.npz")
test_path = os.path.join(DATA_PROC, "test_preprocessed.npz")


def generate_figures():
    print("=" * 70)
    print("GENERATING PUBLICATION DATASET FIGURES")
    print("=" * 70)

    train_data = np.load(train_path)
    test_data = np.load(test_path)

    X_train, y_train = train_data["spectra"], train_data["labels"]
    X_test, y_test = test_data["spectra"], test_data["labels"]
    classes = list(train_data["classes"])
    wavenumbers = train_data["wavenumbers"]

    # Target minerals
    target_a = "Quartz"
    idx_a = classes.index(target_a)
    tr_indices_a = np.where(y_train == idx_a)[0]
    te_indices_a = np.where(y_test == idx_a)[0]
    tr_spec_a = X_train[tr_indices_a[0]]
    te_spec_a = X_test[te_indices_a[0]]

    target_b = "Calcite"
    idx_b = classes.index(target_b)
    tr_indices_b = np.where(y_train == idx_b)[0]
    te_indices_b = np.where(y_test == idx_b)[0]
    tr_spec_b = X_train[tr_indices_b[0]]
    te_spec_b = X_test[te_indices_b[0]]

    # =========================================================================
    # 1. Figure 1: 2x2 Mineral-Matched Side-by-Side Comparison
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(15, 9), sharex=True)

    # Row 1: Quartz
    axes1[0, 0].plot(wavenumbers, tr_spec_a, color="#1f77b4", lw=1.6, label="Train Sample")
    axes1[0, 0].set_title(f"Mineral: {target_a} (Training Set)", fontsize=12, fontweight="bold")
    axes1[0, 0].set_ylabel("Intensity [0, 1]", fontsize=11)
    axes1[0, 0].grid(True, alpha=0.3, linestyle="--")
    axes1[0, 0].legend(loc="upper right", frameon=True)

    axes1[0, 1].plot(wavenumbers, te_spec_a, color="#d62728", lw=1.6, label="Held-out Test Sample")
    axes1[0, 1].set_title(f"Mineral: {target_a} (Held-out Test Set)", fontsize=12, fontweight="bold")
    axes1[0, 1].grid(True, alpha=0.3, linestyle="--")
    axes1[0, 1].legend(loc="upper right", frameon=True)

    # Row 2: Calcite
    axes1[1, 0].plot(wavenumbers, tr_spec_b, color="#2ca02c", lw=1.6, label="Train Sample")
    axes1[1, 0].set_title(f"Mineral: {target_b} (Training Set)", fontsize=12, fontweight="bold")
    axes1[1, 0].set_xlabel("Raman Shift (cm$^{-1}$)", fontsize=11)
    axes1[1, 0].set_ylabel("Intensity [0, 1]", fontsize=11)
    axes1[1, 0].grid(True, alpha=0.3, linestyle="--")
    axes1[1, 0].legend(loc="upper right", frameon=True)

    axes1[1, 1].plot(wavenumbers, te_spec_b, color="#ff7f0e", lw=1.6, label="Held-out Test Sample")
    axes1[1, 1].set_title(f"Mineral: {target_b} (Held-out Test Set)", fontsize=12, fontweight="bold")
    axes1[1, 1].set_xlabel("Raman Shift (cm$^{-1}$)", fontsize=11)
    axes1[1, 1].grid(True, alpha=0.3, linestyle="--")
    axes1[1, 1].legend(loc="upper right", frameon=True)

    plt.suptitle(
        "Exact Mineral-Matched Comparison Between Training & Held-Out Test Partitions\n"
        "(Row 1: Quartz Train vs. Test | Row 2: Calcite Train vs. Test)",
        fontsize=13,
        fontweight="bold",
        y=0.98
    )
    plt.tight_layout()
    fig1_png = os.path.join(IMAGES_DIR, "fig1_mineral_matched_grid.png")
    fig1_pdf = os.path.join(PDF_DIR, "fig1_mineral_matched_grid.pdf")
    fig1.savefig(fig1_png, dpi=300)
    fig1.savefig(fig1_pdf)
    plt.close(fig1)
    print(f"[SAVED] Figure 1 (2x2 Grid) -> {fig1_png} and {fig1_pdf}")

    # =========================================================================
    # 2. Figure 2: Direct Overlay with Drift Annotations
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Quartz Overlay
    r_q = float(np.corrcoef(tr_spec_a, te_spec_a)[0, 1])
    pk_q_tr = float(wavenumbers[np.argmax(tr_spec_a)])
    pk_q_te = float(wavenumbers[np.argmax(te_spec_a)])
    axes2[0].plot(wavenumbers, tr_spec_a, color="#1f77b4", lw=1.8, label="Train Sample")
    axes2[0].plot(wavenumbers, te_spec_a, color="#d62728", lw=1.5, linestyle="--", label="Held-out Test Sample")
    axes2[0].set_title(f"Direct Overlay for {target_a} (Signature Si-O-Si symmetric bending peak at 464 cm$^{{-1}}$)", fontsize=12, fontweight="bold")
    axes2[0].set_ylabel("Normalized Intensity", fontsize=11)
    axes2[0].grid(True, alpha=0.3, linestyle="--")
    axes2[0].legend(loc="upper right", frameon=True)
    axes2[0].axvline(464, color="gray", linestyle=":", alpha=0.7)
    axes2[0].text(475, 0.85, f"464 cm$^{{-1}}$ band ($r={r_q:.3f}$, $\\Delta\\nu={abs(pk_q_tr - pk_q_te):.2f}$ cm$^{{-1}}$)", fontsize=10, color="#333333", fontweight="bold")

    # Calcite Overlay
    r_c = float(np.corrcoef(tr_spec_b, te_spec_b)[0, 1])
    pk_c_tr = float(wavenumbers[np.argmax(tr_spec_b)])
    pk_c_te = float(wavenumbers[np.argmax(te_spec_b)])
    axes2[1].plot(wavenumbers, tr_spec_b, color="#2ca02c", lw=1.8, label="Train Sample")
    axes2[1].plot(wavenumbers, te_spec_b, color="#ff7f0e", lw=1.5, linestyle="--", label="Held-out Test Sample")
    axes2[1].set_title(f"Direct Overlay for {target_b} (Signature CO$_3^{{2-}}$ symmetric stretch at 1085 cm$^{{-1}}$)", fontsize=12, fontweight="bold")
    axes2[1].set_xlabel("Raman Shift (cm$^{-1}$)", fontsize=11)
    axes2[1].set_ylabel("Normalized Intensity", fontsize=11)
    axes2[1].grid(True, alpha=0.3, linestyle="--")
    axes2[1].legend(loc="upper right", frameon=True)
    axes2[1].axvline(1085, color="gray", linestyle=":", alpha=0.7)
    axes2[1].text(790, 0.85, f"1085 cm$^{{-1}}$ band ($r={r_c:.3f}$, $\\Delta\\nu={abs(pk_c_tr - pk_c_te):.2f}$ cm$^{{-1}}$)", fontsize=10, color="#333333", fontweight="bold")

    plt.suptitle(
        "Peak Alignment Between Training & Held-Out Test Partitions (Same Mineral Overlaid)",
        fontsize=13,
        fontweight="bold",
        y=0.98
    )
    plt.tight_layout()
    fig2_png = os.path.join(IMAGES_DIR, "fig2_specimen_peak_alignment.png")
    fig2_pdf = os.path.join(PDF_DIR, "fig2_specimen_peak_alignment.pdf")
    fig2.savefig(fig2_png, dpi=300)
    fig2.savefig(fig2_pdf)
    plt.close(fig2)
    print(f"[SAVED] Figure 2 (Direct Overlay) -> {fig2_png} and {fig2_pdf}")
    print("=" * 70)


if __name__ == "__main__":
    generate_figures()
