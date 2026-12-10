# TinyML Raman Spectroscopy: Hardware-Aware Edge Mineral Identification on Microcontrollers (ESP32)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C.svg)](https://pytorch.org/)
[![Target Hardware](https://img.shields.io/badge/Hardware-ESP32%20%7C%20Xtensa%20LX6%20%40%20240MHz-red.svg)](https://www.espressif.com/)
[![Deployment](https://img.shields.io/badge/Inference-100%25%20Offline%20Edge%20AI-success.svg)]()
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20InVADER%20%2F%20RRUFF-9cf.svg)](https://rruff.info/)
[![Figures](https://img.shields.io/badge/Publication%20Figures-23%20Vector%20PDFs-brightgreen.svg)](paper/figures/)
[![ChemRxiv Preprint](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15013596%2Fv1-blue.svg)](https://doi.org/10.26434/chemrxiv.15013596/v1)

> **Preprint Paper:** Read the manuscript on **[ChemRxiv (DOI: 10.26434/chemrxiv.15013596/v1)](https://doi.org/10.26434/chemrxiv.15013596/v1)** or browse [paper/MANUSCRIPT.md](paper/MANUSCRIPT.md) and the LaTeX source in [paper/arxiv/](paper/arxiv/main.tex).
>
> **An end-to-end TinyML and chemometric pipeline evaluating fixed-point 1D-CNN inference and on-device signal processing across 63 RRUFF mineral classes (including polymorphs and isomorphous solid-solution series) on an ESP32 microcontroller with zero cloud dependency.**

---

## Project Overview

Traditional Raman spectroscopic identification relies on laboratory workstations or cloud APIs. This repository investigates the empirical trade-offs, hardware constraints, and environmental robustness of deploying a complete 4-stage chemometric DSP + quantized INT8 1D-CNN pipeline locally on an **ESP32 microcontroller (Tensilica Xtensa LX6 @ 240 MHz)** across **63 certified mineral species** ($785\text{ nm}$ RRUFF / NASA InVADER dataset).

```text
                             IN-SITU EMBEDDED PIPELINE (ESP32 @ 240 MHz)
  
  [ Raw Raman Spectrum ]  (1,392 Wavenumber Channels, 200 - 1600 cm⁻¹)
            │
            ▼
  [ Stage 1: Cosmic Ray Despiking ] ──────────> 1.02 ms (Whitaker-Hayes Modified Z-Score)
            │
            ▼
  [ Stage 2: Fluorescence Baseline Removal ] ──> 3.70 ms (5th-Order ModPoly, 10 Iterations)
            │
            ▼
  [ Stage 3: Savitzky-Golay & INT8 Scale ] ────> 1.35 ms (Window 11, Poly 3 -> [0, 127] INT8)
            │
            ▼
  [ Stage 4: Fixed-Point INT8 1D-CNN ] ────────> 27.46 ms (3 Conv + 2 FC, 58,239 Params, 57.48 KB ROM)
            │
            ▼
  [ Result: Top-1 & Top-3 Mineral ID ] ───────> 33.52 ms Total (29.8 scans/sec, 8.63 mJ MCU compute)
```

---

## Key Findings & Rigorous Scope Disclosures

1. **In-Situ Microcontroller Execution & Physical Silicon HIL Verification (`ESP32-D0WD-V3` on `COM4`):**
   * **1,000-Iteration `BENCH` Timing (Measured on Silicon):** **$27.46 \pm 0.005\text{ ms}$** ($27,461.9 \pm 5.0\text{ }\mu\text{s}$; $36.4\text{ scans/s}$) for INT8 CNN inference and **$33.52\text{ ms}$** ($33,522.7\text{ }\mu\text{s}$; $29.8\text{ scans/s}$) for the full 4-stage DSP + CNN pipeline ([`results/esp32_bench_serial_log.txt`](results/esp32_bench_serial_log.txt), [`results/esp32_pipeline_breakdown.csv`](results/esp32_pipeline_breakdown.csv)).
   * **150-Sample Live USB UART HIL Verification:** Streaming all 150 raw held-out spectra (`data/raw/holdouttest_raw.pkl`) over UART (`115200 baud`, `SCAN` mode) to the flashed ESP32 achieved **$87.33\%$ ($131/150$) hardware accuracy** at **$33.62 \pm 0.39\text{ ms}$** per scan with **$150/150$ ($100.00\%$) bit-exact prediction agreement** against the fixed-point C++ emulator ([`results/esp32_physical_hardware_evaluated.csv`](results/esp32_physical_hardware_evaluated.csv), [`results/esp32_hil_stream_log.txt`](results/esp32_hil_stream_log.txt)).
   * **On-Boot Calibration Self-Test:** Passes `[SUCCESS] Exact Identification` (`Actinolite -> Actinolite`) in $34.00\text{ ms}$ directly on ESP32 boot.
   * **Exact Memory Footprint (`arduino-cli` + Static Buffers):** **$358{,}568\text{ bytes}$** total compiled Flash ($27\%$ of $1.31\text{ MB}$ partition, of which **$57.48\text{ KB}$** [`58,860 B`] is INT8 weights/biases), **$45{,}204\text{ bytes}$** total global static RAM ($13\%$ of $327{,}680\text{ B}$, leaving $282{,}476\text{ B}$ free), including **$4.81\text{ KB}$** (`4,928 B`) CNN activation buffers and **$22.55\text{ KB}$** (`23,087 B`) DSP + CNN buffers with zero dynamic heap allocation.
   * **Digital Compute Energy:** **$8.63\text{ mJ}$** per full E2E scan for the MCU core ($78\text{ mA} \times 3.3\text{ V} = 257.4\text{ mW}$ active draw; excludes laser diode, TEC, and CCD frontend power).

2. **High-Fidelity INT8 Quantization Concordance:**
   * **Held-Out Top-1 Accuracy:** **$87.33\%$ ($131/150$, 95% Wilson CI $[81.06\%, 91.74\%]$)** for INT8 firmware vs. **$88.00\%$ ($132/150$, CI $[81.83\%, 92.27\%]$)** for Float32 ONNX.
   * **Held-Out Top-3 Accuracy:** **$94.67\%$ ($142/150$)** for both INT8 and Float32 representations.
   * **Parity Metrics:** **$97.33\%$ prediction concordance ($146/150$)**, mean logit cosine similarity **$0.9999$**, and paired exact McNemar $p = 1.0000$ ($b=2, c=1$).

3. **Honest Baseline Trade-Offs, Controlled Augmentation & Environmental Robustness:**
   * **Clean & Specimen-Grouped Accuracy:** On unshifted spectra, `Tiny 1D-CNN` (`87.33%` INT8 / `88.00%` FP32) is statistically indistinguishable from `Linear SVM` (`88.67%`, exact McNemar $p = 0.6875$) and `RBF-SVM` (`89.33%`, $p = 0.5078$). Under **zero-leakage specimen-grouped 5-fold CV** (860 clusters across 999 spectra), `Linear SVM` achieves **$87.49\% \pm 2.30\%$** vs. `Tiny 1D-CNN` **$85.09\% \pm 3.32\%$**.
   * **Low-Photon Shot Noise Superiority:** Across the entire Poisson shot-noise sweep ($100\text{--}20{,}000\text{ photons}$, $9.6\text{--}19.8\text{ dB}$ empirical SNR), `Tiny 1D-CNN` **outperforms every baseline—including physics-augmented SVMs** (**$86.00\%$** at $20\text{k}$ photons and **$76.67\%$** at $100\text{ photons}$, vs. $73.33\%$ unaugmented and $75.33\%$ augmented Linear SVM).
   * **Thermal Drift Behavior:** Under continuous wavenumber shifts, `Tiny 1D-CNN` maintains **$88.00\%$ ($0\text{ cm}^{-1}$)**, **$83.33\%$ ($\pm 5\text{ cm}^{-1}$)**, and **$74.00\%$ ($-10\text{ cm}^{-1}$)**, outperforming unaugmented Linear SVM at $-10\text{ cm}^{-1}$ ($67.33\%$), while physics-augmented SVMs match or exceed it at $+10\text{ cm}^{-1}$ ($74.00\%$ vs. $68.00\%$) because the CNN's flattened dense head (`32 × 22 -> 64`) loses full translation invariance across strided pooling boundaries.
   * **Flash Scalability ($O(1)$ Feature Extractor):** `Tiny 1D-CNN` requires only $57.48\text{ KB}$ of weight Flash ($54.8\text{ KB}$ extractor + $68\text{ B/class}$), whereas `Cosine KNN` requires $1{,}154.11\text{ KB}$ in INT8 ($88\%$ of app partition) or $4{,}616.44\text{ KB}$ in Float32 for $N_{\text{train}}=849$ spectra.

4. **Spectroscopic & Planetary Instrument Context:**
   * RRUFF spectra are acquired at **$785\text{ nm}$** (near-IR). Planetary Raman instruments operate at shorter wavelengths—**SHERLOC** on Mars 2020 at $248.6\text{ nm}$ deep-UV (Bhartia et al., 2021) and **SuperCam / ExoMars RLS** at $532\text{ nm}$—which yield $\lambda^{-4}$ higher scattering cross-sections and distinct fluorescence/resonance profiles.
   * Vibrational assignments distinguish the $\alpha$-quartz **$464\text{ cm}^{-1}$ symmetric Si–O–Si bending mode** from carbonate **$1085\text{ cm}^{-1}$ $\nu_1(\text{CO}_3^{2-})$ symmetric stretching**, and distinguish true **polymorphs** (e.g., Microcline vs. Orthoclase, $\text{KAlSi}_3\text{O}_8$) from **isomorphous solid-solution series** (e.g., Calcite $\text{CaCO}_3$ vs. Dolomite $\text{CaMg}(\text{CO}_3)_2$).

---

## Empirical Benchmark Suite

### 1. Zero-Leakage Specimen-Grouped 5-Fold CV (999 Spectra, 860 Specimen Clusters)
To eliminate twin-specimen scans splitting across folds (in the original split, $60/150$ [$40.0\%$] held-out test spectra share Pearson $r > 0.98$ with a same-class training scan), spectra are clustered by complete linkage ($r \ge 0.98$) and evaluated via `StratifiedGroupKFold` ([`results/baselines_specimen_grouped_5fold_cv.csv`](results/baselines_specimen_grouped_5fold_cv.csv)):

| Model Architecture | Grouping / Strategy | Mean Accuracy (%) | Macro F1-Score (%) | On-Chip Weight Flash (INT8 / FP32) |
| :--- | :--- | :--- | :--- | :--- |
| **Linear SVM ($C=1.0$)** | `StratifiedGroupKFold` (860 clusters) | **87.49 ± 2.30** | **86.79 ± 2.86** | 85.89 KB / 342.87 KB |
| **RBF-SVM ($C=50.0$)** | `StratifiedGroupKFold` (860 clusters) | **86.89 ± 2.12** | **86.68 ± 2.40** | N/A / ~142–350 KB (SVs) |
| **Tiny 1D-CNN (Proposed)** | `StratifiedGroupKFold` (860 clusters) | **85.09 ± 3.32** | **84.39 ± 4.24** | **57.48 KB** (4.81 KB CNN BSS) |
| **Random Forest (100 Trees)** | `StratifiedGroupKFold` (860 clusters) | 84.39 ± 3.15 | 83.40 ± 3.65 | N/A / 408.20 KB |
| **Cosine KNN ($k=1$)** | `StratifiedGroupKFold` (860 clusters) | 83.58 ± 1.60 | 82.54 ± 2.34 | 1,154.11 KB / 4,616.44 KB |
| **Lag-Search SAM ($\pm 5$ bins)** | `StratifiedGroupKFold` (860 clusters) | 71.97 ± 1.29 | 71.40 ± 0.95 | 85.64 KB (centroids) |
| **PLS-DA (35 LVs)** | `StratifiedGroupKFold` (860 clusters) | 67.07 ± 2.01 | 57.63 ± 1.78 | N/A / 195.40 KB |

*(For backward comparability with prior benchmarks on the 849-sample training split, ungrouped stratified 5-fold CV is also logged in [`results/baselines_5fold_cv.csv`](results/baselines_5fold_cv.csv), where Tiny 1D-CNN achieves $87.04\% \pm 1.47\%$.)*

### 2. Held-Out Test Set Evaluation, 95% Wilson CIs & Paired McNemar Tests ($N = 150$, Shift = $0\text{ cm}^{-1}$)
Logged in [`results/statistical_significance_tests.csv`](results/statistical_significance_tests.csv) and [`results/mcnemar_pairwise_tests.csv`](results/mcnemar_pairwise_tests.csv):

| Model | Top-1 Accuracy (%) | 95% Wilson Score CI | Exact McNemar $p$ vs. INT8 CNN |
| :--- | :--- | :--- | :--- |
| **RBF-SVM (Aug, $C=50.0$)** | 90.00% (135/150) | [84.16%, 93.85%] | 0.3438 (n.s.) |
| **RBF-SVM ($C=50.0$)** | 89.33% (134/150) | [83.38%, 93.33%] | 0.5078 (n.s.) |
| **Linear SVM ($C=1.0$)** | 88.67% (133/150) | [82.60%, 92.80%] | 0.6875 (n.s.) |
| **Linear SVM (Aug, $C=1.0$)** | 88.67% (133/150) | [82.60%, 92.80%] | 0.6875 (n.s.) |
| **Tiny 1D-CNN (Float32 ONNX)** | **88.00% (132/150)** *(94.67% Top-3)* | **[81.83%, 92.27%]** | 1.0000 (n.s.) |
| **Tiny 1D-CNN (Embedded INT8)** | **87.33% (131/150)** *(94.67% Top-3)* | **[81.06%, 91.74%]** | — |
| **Random Forest (100 Trees)** | 86.00% (129/150) | [79.54%, 90.66%] | 0.7744 (n.s.) |
| **Cosine KNN ($k=1$)** | 84.67% (127/150) | [78.04%, 89.56%] | 0.3438 (n.s.) |
| **Lag-Search SAM ($\pm 5$ bins)** | 72.67% (109/150) | [65.04%, 79.17%] | 0.0001 ($p < 0.001$) |
| **PLS-DA (35 LVs)** | 65.33% (98/150) | [57.42%, 72.48%] | < 0.0001 ($p < 0.001$) |

### 3. Confidence Calibration & Selective Reject-Option Curve (`calibration_reject_curve.csv`)
Raw Float32 ONNX softmax calibration yields $\text{ECE}_{10} = 0.0891$ ($\text{NLL} = 0.9498$). Applying a confidence reject threshold enables reliable field abstention on ambiguous spectra:
* Threshold $\ge 0.70$: **$92.67\%$ coverage** ($139/150$) $\rightarrow$ **$90.65\%$ selective accuracy**
* Threshold $\ge 0.90$: **$84.67\%$ coverage** ($127/150$) $\rightarrow$ **$93.70\%$ selective accuracy**
* Threshold $\ge 0.95$: **$79.33\%$ coverage** ($119/150$) $\rightarrow$ **$95.80\%$ selective accuracy**

### 4. Physical ESP32 Execution Breakdown (`results/esp32_pipeline_breakdown.csv` & `results/esp32_bench_serial_log.txt`)
Measured across 1,000 continuous iterations on `ESP32-D0WD-V3` (`Xtensa LX6 @ 240 MHz`) via hardware microsecond timers (`micros()`):

| Processing Stage | Implementation / Algorithm | Latency (ms) | Time Share (%) | MCU Energy @ 3.3V (mJ) | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cosmic Ray Despiking** | Whitaker-Hayes Modified Z-Score | 1.02 ms ($1{,}017.3\text{ }\mu\text{s}$) | 3.03% | 0.26 mJ | 1,000-Run Physical `BENCH` |
| **Baseline Removal** | 5th-Order ModPoly (10 Iterations) | 3.70 ms ($3{,}697.2\text{ }\mu\text{s}$) | 11.03% | 0.95 mJ | 1,000-Run Physical `BENCH` |
| **Savitzky-Golay & Scaling** | Window 11, Poly 3 + `[0, 127]` INT8 | 1.35 ms ($1{,}346.3\text{ }\mu\text{s}$) | 4.02% | 0.35 mJ | 1,000-Run Physical `BENCH` |
| **Fixed-Point INT8 Inference** | 3 Conv1D + 2 Dense Layers | **27.46 ms** ($27{,}461.9\text{ }\mu\text{s}$) | 81.92% | 7.07 mJ | 1,000-Run Physical `BENCH` |
| **Total In-Situ Pipeline** | **End-to-End Edge Execution** | **33.52 ms** ($33{,}522.7\text{ }\mu\text{s}$) | **100.00%** | **8.63 mJ** | **1,000-Run `BENCH` (`29.8 scans/s`)** |

---

## Complete Publication Figures Suite (Figures 1 – 23)

All 23 figures are generated programmatically from empirical datasets and CSV logs in dual formats:
- **`paper/figures/images/`**: 300 DPI raster PNGs.
- **`paper/figures/pdf/`**: True vector PDFs (33 KB – 124 KB each, zero wrapped raster images).

```text
paper/figures/
├── images/                                         # 300 DPI Camera-Ready PNGs
│   ├── fig1_mineral_matched_grid.png               # Quartz & Calcite Train vs. Test Comparison
│   ├── fig2_specimen_peak_alignment.png            # Peak Alignment & Inter-Scan Drift/Correlation
│   ├── fig3_dsp_parity.png                         # Python SciPy vs. C++ Fixed-Formula DSP Parity
│   ├── fig4_drift_resilience.png                   # Wavenumber Drift Sweep (±10 cm⁻¹) incl. Aug SVMs
│   ├── fig5_noise_robustness.png                   # Photon Shot Noise Sweep (100 - 20k Photons)
│   ├── fig6_baseline_5fold_cv.png                  # Zero-Leakage Specimen-Grouped 5-Fold CV (860 Clusters)
│   ├── fig7_int8_firmware_parity.png               # Float32 ONNX vs. INT8 Firmware Parity (97.3% Concordance)
│   ├── fig8_esp32_hardware_profile.png             # ESP32 Execution Latency & Static Memory Breakdown
│   ├── fig9_storage_scalability_library_expansion.png # Weight Flash Scaling (10 - 500 Mineral Classes)
│   ├── fig10_explainable_saliency.png              # Receptive Field Saliency (Quartz Bend & Calcite Stretch)
│   ├── fig11_latent_tsne_manifold.png              # 2D t-SNE Embedding of 64-D Latent Bottleneck
│   ├── fig12_held_out_confusion_matrix.png         # 63-Class Normalized Confusion Matrix (INT8)
│   ├── fig13_battery_autonomy.png                  # MCU Digital Compute Energy Projection (Excl. Optical Frontend)
│   ├── fig14_signal_anatomy_preprocessing.png      # 4-Stage Raw Signal Anatomy & ModPoly DSP Steps
│   ├── fig15_edge_pareto_frontier.png              # Accuracy vs. Flash Trade-Off (Specimen-Grouped CV)
│   ├── fig16_radar_5axis_benchmark.png             # CSV-Driven 5-Axis Multi-Criteria Comparison
│   ├── fig17_spectral_shift_receptive_field.png    # Wavenumber Shift vs. Conv2 Receptive Field (~67 cm⁻¹)
│   ├── fig18_multiclass_spectral_fingerprints.png  # Preprocessed 1D Raman Silicate Fingerprints
│   ├── fig19_dual_stress_tolerance_envelope.png    # Dual-Stress Tolerance Envelope (Drift x Noise)
│   ├── fig20_geochemical_family_saliency.png       # Geochemical Family x Wavenumber 1D-CNN Saliency
│   ├── fig21_mineral_spectral_similarity.png       # Pairwise Geochemical Mineral Cosine Similarity
│   ├── fig22_isomorph_polymorph_saliency.png       # Isomorphous Series & Polymorphic Saliency
│   └── fig23_cnn_layer_feature_hierarchy.png       # Deep Feature Hierarchy Evolution Across CNN Depth
└── pdf/                                            # Matching True Vector PDFs (fig1 - fig23)
```

---

## How to Run, Test & Reproduce

### 1. Run Verification Tests (DSP Parity, INT8 Parity, End-to-End Firmware Boundary)
```powershell
pytest tests/test_dsp_parity.py tests/test_firmware_emulator_parity.py -v
```

### 2. Re-Train & Export Synchronized Firmware Headers
```powershell
python scripts/train_cnn.py
python scripts/export_int8_weights.py
```

### 3. Run Benchmarks, Sweeps & Statistical Rigor Suite
```powershell
python scripts/evaluate_specimen_cv.py
python scripts/evaluate_cnn_specimen_cv.py
python scripts/evaluate_drift_sweep.py
python scripts/evaluate_noise_sweep.py
python scripts/evaluate_statistical_rigor.py
```

### 4. Regenerate All 23 Vector Figures
```powershell
python scripts/build_publication_figures.py
```

---

## Citation

If you use this codebase, firmware, or benchmark results, please cite the ChemRxiv preprint:

```bibtex
@article{kataria2026ramanedge,
  author  = {Kataria, Arav},
  title   = {Raman-Edge: Embedded In-Situ Mineral Raman Spectroscopy via Boundary-Aligned INT8 1D-CNNs on Resource-Constrained Microcontrollers},
  journal = {ChemRxiv},
  year    = {2026},
  month   = {12},
  doi     = {10.26434/chemrxiv.15013596/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15013596/v1}
}
```
