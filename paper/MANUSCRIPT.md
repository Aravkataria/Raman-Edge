# Raman-Edge: Embedded In-Situ Mineral Raman Spectroscopy via Boundary-Aligned INT8 1D-CNNs on Resource-Constrained Microcontrollers

> **Published Preprint (ChemRxiv):** [https://doi.org/10.26434/chemrxiv.15013596/v1](https://doi.org/10.26434/chemrxiv.15013596/v1)
> **Preprint LaTeX Source:** [`paper/arxiv/main.tex`](arxiv/main.tex) and [`paper/arxiv/references.bib`](arxiv/references.bib) using [`tmlr.sty`](arxiv/tmlr.sty) / [`tmlr.bst`](arxiv/tmlr.bst) (`[preprint]` mode).
> **Repository:** <https://github.com/Aravkataria/Raman-Edge.git>

---

## Abstract

In-situ Raman spectroscopy enables non-destructive mineralogical identification across planetary exploration and field geology, yet autonomous instruments operating under milliwatt compute budgets and kilobyte-scale memory cannot offload spectra to cloud servers or store large reference libraries on-chip. We present **Raman-Edge**, an end-to-end chemometric digital signal processing (DSP) and fixed-point INT8 1D convolutional neural network (`TinyRamanCNN`) deployed directly on a physical **ESP32-D0WD-V3** microcontroller (Xtensa LX6 @ 240 MHz) for 63-class mineral classification across $1{,}392$-bin spectra ($\approx 100$–$1{,}500\text{ cm}^{-1}$, $\Delta\nu \approx 1.0065\text{ cm}^{-1}$). The entire four-stage firmware—Whitaker–Hayes despiking ($1.02\text{ ms}$), precomputed block-diagonal 5th-order ModPoly fluorescence removal ($3.70\text{ ms}$), Savitzky–Golay smoothing with asymmetric $[0, 127]$ INT8 quantization ($1.35\text{ ms}$), and $58{,}239$-parameter INT8 inference ($27.46 \pm 0.005\text{ ms}$)—executes on silicon in **$33.52\text{ ms}$ end-to-end ($29.8\text{ scans/s}$, $8.63\text{ mJ}$ MCU compute energy)** within **$57.48\text{ KB}$** of model weight Flash and **$22.55\text{ KB}$** of total DSP+CNN static RAM ($4.81\text{ KB}$ CNN buffers). Hardware-in-the-loop UART evaluation over $N=150$ air-gapped RRUFF spectra achieves **$87.33\%$ accuracy** ($131/150$, 95% Wilson CI $[81.06\%, 91.74\%]$), **$100.00\%$ ($150/150$) prediction concordance** with a bit-exact C++ emulator, and **$97.33\%$ ($146/150$) agreement** with Float32 ONNX ($88.00\%$, exact McNemar $p=1.0000$, mean logit cosine similarity $0.9999$).

Beyond raw embedded deployment, we document three methodological findings critical to trustworthy TinyML spectroscopy:
1. **End-to-End Boundary Parity:** An asymmetric quantization boundary mismatch ($[-128, 127]$ vs. $[0, 127]$) masked by isolated unit parity tests collapses hardware accuracy to $31.33\%$ until aligned end-to-end.
2. **Honest Baseline & Noise Trade-offs:** Under zero-leakage specimen-grouped cross-validation ($860$ clusters) and clean test spectra, well-tuned support vector machines match or marginally exceed compact CNNs ($88.67\%$–$90.00\%$, McNemar $p > 0.34$), whereas `TinyRamanCNN` leads across **every** low-photon shot-noise regime down to $100$ photons ($76.67\%$ vs. $73.33\%$–$75.33\%$) while preserving $O(1)$ Flash scaling relative to $1{,}154.11\text{ KB}$ prototype codebooks.
3. **Positional Specificity & Selective Triage:** Replacing spatial flattening ($32 \times 22$) with Global Average Pooling collapses clean accuracy from $86.93 \pm 1.01\%$ to $32.54 \pm 5.72\%$ across five seeds because crystal-lattice phonon identification relies fundamentally on global wavenumber coordinates. Selective confidence abstention ($\tau \ge 0.95$) elevates physical ESP32 accuracy to **$95.00\%$** at $80.00\%$ coverage ($\text{ECE} = 0.0839$).

---

## 1. Introduction & Scientific Motivation

Planetary instruments such as **SHERLOC** ($248.6\text{ nm}$ deep-UV; Bhartia et al., 2021) and **SuperCam** ($532\text{ nm}$; Wiens et al., 2021) on Mars 2020 *Perseverance*, along with ExoMars **RLS** (Rull et al., 2017), use Raman scattering to interrogate crystal-lattice phonon modes. Deploying deep neural models directly on field microcontrollers requires executing cosmic-ray despiking, fluorescence subtraction, smoothing, quantization, and inference entirely on-chip inside tens of kilobytes of RAM/Flash without silent boundary bugs or pooling layers that erase wavenumber coordinates.

---

## 2. Dataset, Leakage Audit & Specimen-Grouped Protocol

- **Curated Archive:** 63 certified RRUFF mineral species ($785\text{ nm}$ unoriented excitation; Lafuente et al., 2015) totaling 999 spectra ($N_{\text{train}} = 849$, $N_{\text{test}} = 150$), uniformly resampled onto $L = 1{,}392$ bins ($\approx 100$–$1{,}500\text{ cm}^{-1}$, $\Delta\nu \approx 1.0065\text{ cm}^{-1}\text{/bin}$).
- **Pairwise Pearson Leakage Audit ([`results/spectral_leakage_audit.csv`](../results/spectral_leakage_audit.csv)):** $40/150$ ($26.7\%$) test spectra share $r > 0.99$ with a training neighbor ($1$-NN $= 97.5\%$) and $63/150$ ($42.0\%$) share $r > 0.98$, whereas $87/150$ ($58.0\%$) have $r \le 0.98$ ($1$-NN $= 78.2\%$). Pure stoichiometric endmembers exhibit high cross-specimen correlation due to physical Raman tensor invariants, whereas solid-solution members test genuine generalization.
- **Zero-Leakage 5-Fold CV:** `StratifiedGroupKFold` over **860 agglomerative specimen clusters** ($r > 0.98$) prevents correlated fragments from spanning train and validation folds.

| | |
| :---: | :---: |
| ![Mineral Grid](figures/images/fig1_mineral_matched_grid.png) | ![Peak Alignment](figures/images/fig2_specimen_peak_alignment.png) |

---

## 3. On-Device Chemometric DSP & INT8 Architecture

1. **Deterministic C++ DSP ([`raman_dsp.h`](../firmware/esp32_raman_classifier/raman_dsp.h)):**
   - **Whitaker–Hayes Despiking (2018):** In-place Quickselect $O(N)$ modified $z$-score ($\text{threshold}=6.0$) in static BSS buffers (`s_dsp_work_buf`, `s_dsp_diff_buf`).
   - **Precomputed Block-Diagonal 5th-Order ModPoly (Lieber & Mahadevan-Jansen, 2003):** Exploits symmetry on $x \in [-1, 1]$ so odd cross-moments vanish, storing $(A^\top A)^{-1}$ offline as decoupled $3 \times 3$ matrices (`G_INV_EVEN`, `G_INV_ODD`) over $n_{\text{iter}}=10$.
   - **Savitzky–Golay Filtering (1964):** Window $11$, degree $3$, mirror boundary padding + ReLU clamp.
   - **Asymmetric $[0, 127]$ INT8 Quantization:** Scale $1/127$, zero point $0$.
2. **`TinyRamanCNN` ([`src/model.py`](../src/model.py)):** `Conv1d(1->16, k=15, s=4, p=7)` + MaxPool(2) $\to$ `Conv1d(16->32, k=7, s=2, p=3)` + MaxPool(2) $\to$ `Conv1d(32->32, k=5, s=2, p=2)` $\to$ Flatten($32 \times 22 = 704$) $\to$ `Linear(704->64)` + Dropout($0.2$) $\to$ `Linear(64->63)`. Total: **$58{,}239$ parameters** ($58{,}032$ weights + $207$ biases), **$557{,}056$ MACs**, **$57.48\text{ KB}$** Flash weights (`58,860 B`), **$4.81\text{ KB}$** CNN activation scratchpad (`4,928 B`), and **$22.55\text{ KB}$** total DSP+CNN static RAM (`23,087 B`).
3. **Boundary Quantization Case Study:** Aligning both Python and C++ to $[0, 127]$ ($z_{\text{in}}=0$) resolved a $31.33\%$ boundary collapse caused by an earlier $[-128, 127]$ mismatch and restored boot calibration (`Actinolite -> Actinolite [SUCCESS]`, $34.00\text{ ms}$); `Serial.setRxBufferSize(8192)` eliminated silent ring-buffer drops on $5{,}568$-byte UART transmissions.

| | |
| :---: | :---: |
| ![Signal Anatomy](figures/images/fig14_signal_anatomy_preprocessing.png) | ![DSP Parity](figures/images/fig3_dsp_parity.png) |

---

## 4. Empirical Results

### 4.1 Specimen-Grouped 5-Fold CV & Held-Out Statistical Comparison

| Model | 5-Fold CV Acc (%) | Held-Out Acc (%) | 95% Wilson CI | McNemar $p$ vs. INT8 |
| :--- | :---: | :---: | :---: | :---: |
| RBF-SVM (Aug, $C=50.0$) | — | 90.00 (135/150) | [84.16%, 93.85%] | 0.3438 |
| RBF-SVM ($C=50.0$) | $86.89 \pm 2.12$ | 89.33 (134/150) | [83.38%, 93.33%] | 0.5078 |
| Linear SVM (Aug, $C=1.0$) | — | 88.67 (133/150) | [82.60%, 92.80%] | 0.6875 |
| Linear SVM ($C=1.0$) | $87.49 \pm 2.30$ | 88.67 (133/150) | [82.60%, 92.80%] | 0.6875 |
| **Tiny 1D-CNN (Float32 ONNX)** | **$85.09 \pm 3.32$** | **88.00 (132/150)** | **[81.83%, 92.27%]** | **1.0000** |
| **Tiny 1D-CNN (ESP32 INT8)** | — | **87.33 (131/150)** | **[81.06%, 91.74%]** | **—** |
| Random Forest (100 Trees) | $84.39 \pm 3.15$ | 86.00 (129/150) | [79.54%, 90.66%] | 0.7744 |
| Cosine KNN ($k=1$) | $83.58 \pm 1.60$ | 84.67 (127/150) | [78.04%, 89.56%] | 0.3438 |
| Lag-Search SAM ($\pm 5$ bins) | $71.97 \pm 1.29$ | 72.67 (109/150) | [65.04%, 79.17%] | 0.0001 |
| PLS-DA (35 Components) | $67.07 \pm 2.01$ | 65.33 (98/150) | [57.42%, 72.48%] | $<0.0001$ |

Exact McNemar tests confirm zero quantization degradation ($b=2, c=1, p=1.0000$, $97.33\%$ [$146/150$] agreement, $0.9999$ mean logit cosine similarity). The four discordant samples (Diopside, Tremolite, Sphalerite, and Almandine vs. Pyrope garnet) all exhibit logit cosine similarity $\ge 0.9997$.

| | |
| :---: | :---: |
| ![5-Fold CV](figures/images/fig6_baseline_5fold_cv.png) | ![INT8 Parity](figures/images/fig7_int8_firmware_parity.png) |

### 4.2 Physical ESP32-D0WD-V3 Profiling (`COM4`)

Across $1{,}000$ continuous hardware `BENCH` runs (`arduino-cli` sketch: $358{,}568\text{ B}$ [27%] Flash, $45{,}204\text{ B}$ [13%] global static RAM):
- **Despiking:** $1{,}017.3\ \mu\text{s}$ ($1.02\text{ ms}$, $3.03\%$)
- **ModPoly Baseline (10 iter):** $3{,}697.2\ \mu\text{s}$ ($3.70\text{ ms}$, $11.03\%$)
- **Savitzky–Golay + INT8 Quantization:** $1{,}346.3\ \mu\text{s}$ ($1.35\text{ ms}$, $4.02\%$)
- **INT8 `TinyRamanCNN` Inference:** $27{,}461.9\ \mu\text{s}$ ($27.46 \pm 0.005\text{ ms}$, $81.92\%$)
- **Total End-to-End Edge Pipeline:** **$33{,}522.7\ \mu\text{s}$ ($33.52\text{ ms}$, $29.8\text{ scans/s}$, $8.63\text{ mJ}$ MCU compute energy only)**
- **Live 150-Sample Raw UART HIL:** $87.33\%$ ($131/150$), $33.62 \pm 0.39\text{ ms/scan}$, **$150/150$ ($100.00\%$) emulator agreement**.

| | |
| :---: | :---: |
| ![Hardware Profile](figures/images/fig8_esp32_hardware_profile.png) | ![Storage Scaling](figures/images/fig9_storage_scalability_library_expansion.png) |

### 4.3 Wavenumber Drift, Photon Shot Noise, and GAP / 5-Seed Ablations

- **Drift vs. Shot Noise:** Under $+10\text{ cm}^{-1}$ drift, physics-augmented SVMs achieve $74.00\%$ vs. $68.00\%$ (single-seed) / $72.93 \pm 2.78\%$ (5-seed CNN), whereas across **all Poisson photon-starvation levels** ($20{,}000$ down to $100$ photons / $9.61\text{ dB}$ empirical SNR), `TinyRamanCNN` leads every baseline ($86.00\%$ at $20{,}000$; $82.67\%$ at $1{,}000$; **$76.67\%$** vs. $75.33\%$ Linear SVM Aug / $73.33\%$ unaugmented Linear SVM at $100$ photons).
- **Multi-Seed Stability & GAP Failure ([`results/tmlr_ablations.csv`](../results/tmlr_ablations.csv)):** Across seeds $42$–$46$, `TinyRamanCNN` (Flatten $32 \times 22$, $58{,}239$ params) achieves **$86.93 \pm 1.01\%$** clean ($92.67 \pm 1.18\%$ Top-3, $85.52 \pm 1.37\%$ Macro-$F_1$), whereas `TinyRamanCNN-GAP` (Global Average Pooling, $15{,}231$ params) collapses to **$32.54 \pm 5.72\%$** clean ($23.13 \pm 5.17\%$ Macro-$F_1$), confirming that absolute wavenumber coordinate retention is vital.
- **Calibration & Reject Option ([`results/calibration_reject_curve.csv`](../results/calibration_reject_curve.csv)):** Physical ESP32 INT8 achieves $\text{ECE} = 0.0839$ (Float32 ONNX $\text{ECE}=0.0891$, $\text{NLL}=0.9498$); abstaining below $\tau = 0.95$ boosts hardware accuracy to **$95.00\%$** ($114/120$) at $80.00\%$ coverage.

| | |
| :---: | :---: |
| ![Drift Sweep](figures/images/fig4_drift_resilience.png) | ![Shot Noise](figures/images/fig5_noise_robustness.png) |
| ![Explainable Saliency](figures/images/fig10_explainable_saliency.png) | ![Isomorph Saliency](figures/images/fig22_isomorph_polymorph_saliency.png) |

---

## 5. Limitations & Reproducibility

All spectra use $785\text{ nm}$ laboratory RRUFF acquisitions (requiring domain transfer for $248.6\text{ nm}$ UV or $532\text{ nm}$ excitation); measured $33.52\text{ ms}$ / $8.63\text{ mJ}$ budgets cover MCU computation only (excluding laser/detector subsystems). All evaluation scripts, unit/integration parity checks (`pytest`), CSV artifacts, and 23 vector PDF figures (`paper/figures/pdf/`) are preserved in <https://github.com/Aravkataria/Raman-Edge.git>.
