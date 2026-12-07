"""
Generates Publication Figure 3:
Python vs. ESP32 C++ DSP Mathematical Parity with Inset Plot & Residual Panel.

Inputs:
- Real raw spectrum from data/raw/fullsup_raw.pkl
- Preprocessed with Python SciPy pipeline
- Preprocessed with ESP32 C++ bit-exact DSP routine
Outputs:
- paper/figures/fig3_dsp_parity.png (High-Res 300 DPI publication figure)
"""

import os
import sys
import pickle
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "paper", "figures")
IMAGES_DIR = os.path.join(FIG_DIR, "images")
PDF_DIR = os.path.join(FIG_DIR, "pdf")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from src.preprocessing import preprocess_spectrum
from tests.test_dsp_parity import c_emulator_dsp


def generate_figure_3():
    print("=" * 70)
    print("GENERATING FIGURE 3: PYTHON VS. C++ DSP PARITY WITH INSET")
    print("=" * 70)

    raw_path = os.path.join(BASE_DIR, "data", "raw", "fullsup_raw.pkl")
    with open(raw_path, "rb") as f:
        df = pickle.load(f)

    # Use first spectrum (same one verified by user in Step 1)
    raw = df.iloc[0, :-1].values.astype(np.float32)
    py_out = preprocess_spectrum(raw, spike_thresh=6.0, polyorder=5, niter=10)
    c_out, _ = c_emulator_dsp(raw, niter=10, threshold=6.0)

    residual = py_out - c_out
    bins = np.arange(len(py_out))

    # Create figure with 2 subplots (Main Overlay on Top, Micro-Residual on Bottom)
    fig, (ax_main, ax_res) = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2.5, 1]}, sharex=True
    )

    # 1. Main Overlay Panel
    ax_main.plot(bins, py_out, color="#1f77b4", lw=1.8, label="Python SciPy Preprocessed")
    ax_main.plot(bins, c_out, color="#ff7f0e", lw=1.5, linestyle="--", label="C++ Fixed-Formula DSP Emulator (raman_dsp.h)")
    ax_main.set_title("Python SciPy vs. C++ Firmware DSP Output Overlay & Mathematical Parity", fontsize=13, fontweight="bold")
    ax_main.set_ylabel("Normalized Intensity", fontsize=11)
    ax_main.grid(True, alpha=0.3, linestyle="--")
    ax_main.legend(loc="upper right", frameon=True, fontsize=10)

    # 2. Inset Zoom Panel (Zooming in on sharp vibrational peak between bins 50 and 90)
    ax_ins = inset_axes(ax_main, width="32%", height="40%", loc="center right", borderpad=2.0)
    ax_ins.plot(bins, py_out, color="#1f77b4", lw=2.0)
    ax_ins.plot(bins, c_out, color="#ff7f0e", lw=1.6, linestyle="--")
    ax_ins.set_xlim(45, 95)
    ax_ins.set_ylim(0.0, 1.05)
    ax_ins.grid(True, alpha=0.3, linestyle=":")
    ax_ins.set_title("Magnified Peak (Bins 45-95)", fontsize=9, fontweight="bold")
    mark_inset(ax_main, ax_ins, loc1=2, loc2=4, fc="none", ec="0.5", lw=0.8, linestyle=":")

    # 3. Micro-Residual Panel
    ax_res.plot(bins, residual, color="#d62728", lw=1.2, label="Bin-by-Bin Residual ($y_{\\mathrm{Python}} - y_{\\mathrm{C++}}$)")
    ax_res.axhline(0.0, color="gray", linestyle=":", alpha=0.8)
    ax_res.set_ylim(-0.0005, 0.0005)
    mae_val = float(np.mean(np.abs(residual)))
    ax_res.set_title(f"Bin-by-Bin Residual Error (MAE $= {mae_val:.2e}$)", fontsize=11, fontweight="bold")
    ax_res.set_xlabel("Detector Channel Index (0 - 1391)", fontsize=11)
    ax_res.set_ylabel("Residual Error", fontsize=10)
    ax_res.grid(True, alpha=0.3, linestyle="--")
    ax_res.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    png_path = os.path.join(IMAGES_DIR, "fig3_dsp_parity.png")
    pdf_path = os.path.join(PDF_DIR, "fig3_dsp_parity.pdf")
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.close()

    print(f"[SUCCESS] Figure 3 generated: {png_path} and {pdf_path}")
    print("=" * 70)


if __name__ == "__main__":
    generate_figure_3()
