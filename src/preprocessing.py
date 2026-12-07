"""
Unified Chemometric Preprocessing Module for Raman Spectroscopy:
1. Cosmic Ray Spike Removal (Whitaker & Hayes Modified Z-Score on first differences)
2. ModPoly Fluorescence Baseline Removal (Iterative 5th-degree polynomial fit)
3. Savitzky-Golay Filtering (Window length 11, polynomial order 3, mirror reflection)
4. Intensity Normalization & INT8 Quantization ([0, 127], zero_point = 0)

Bit-for-bit mathematical parity with ESP32 C++ firmware (firmware/esp32_raman_classifier/raman_dsp.h).
"""

import numpy as np
from scipy.signal import savgol_filter


def remove_cosmic_rays(y: np.ndarray, threshold: float = 6.0) -> np.ndarray:
    """
    Whitaker & Hayes (2018) Cosmic Ray Despiking:
    Modified Z-score of first differences.
    """
    y_clean = y.copy().astype(np.float32)
    diff = np.diff(y_clean)
    median_diff = np.median(diff)
    mad = np.median(np.abs(diff - median_diff))

    if mad < 1e-6:
        mad = 1e-6

    # Modified Z-score
    modified_z = 0.6745 * np.abs(diff - median_diff) / mad
    spikes = np.where(modified_z > threshold)[0]

    for spike_idx in spikes:
        idx = spike_idx + 1
        if 0 < idx < len(y_clean) - 1:
            y_clean[idx] = (y_clean[idx - 1] + y_clean[idx + 1]) * 0.5

    return y_clean


def baseline_modpoly(y: np.ndarray, polyorder: int = 5, niter: int = 10) -> np.ndarray:
    """
    Modified Polynomial Fitting (ModPoly) for Fluorescence Baseline Estimation
    (Lieber & Mahadevan-Jansen, 2003).
    Fits an iterative polynomial on normalized coordinate x in [-1, 1].
    """
    L = len(y)
    x = np.linspace(-1.0, 1.0, L, dtype=np.float64)
    b = y.copy().astype(np.float64)

    for _ in range(niter):
        coeffs = np.polyfit(x, b, polyorder)
        p = np.polyval(coeffs, x)
        b = np.minimum(b, p)

    return np.maximum(y - p, 0.0).astype(np.float32)


def denoise_savgol(y: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    """
    Savitzky-Golay polynomial filter with mirror reflection at boundaries.
    """
    filtered = savgol_filter(y, window_length=window_length, polyorder=polyorder, mode="mirror")
    return np.maximum(filtered, 0.0).astype(np.float32)


def normalize_minmax(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Min-Max intensity normalization to [0, 1].
    """
    y_min = np.min(y)
    y_max = np.max(y)
    rng = y_max - y_min
    if rng < eps:
        return np.zeros_like(y, dtype=np.float32)
    return ((y - y_min) / rng).astype(np.float32)


def quantize_to_int8(y_norm: np.ndarray) -> np.ndarray:
    """
    Quantize normalized [0, 1] spectrum to signed INT8 [0, 127] (scale = 1/127, zero_point = 0).
    """
    q = np.round(y_norm * 127.0)
    return np.clip(q, 0, 127).astype(np.int8)


def preprocess_spectrum(
    spectrum: np.ndarray,
    despike: bool = True,
    remove_baseline: bool = True,
    denoise: bool = True,
    normalize: bool = True,
    spike_thresh: float = 6.0,
    polyorder: int = 5,
    niter: int = 10,
    sg_window: int = 11,
    sg_poly: int = 3
) -> np.ndarray:
    """
    Full Chemometric Preprocessing Pipeline:
    1. Cosmic ray despiking
    2. ModPoly fluorescence subtraction
    3. Savitzky-Golay filtering
    4. Min-max normalization
    """
    y = np.array(spectrum, dtype=np.float32)

    if despike:
        y = remove_cosmic_rays(y, threshold=spike_thresh)

    if remove_baseline:
        y = baseline_modpoly(y, polyorder=polyorder, niter=niter)

    if denoise:
        y = denoise_savgol(y, window_length=sg_window, polyorder=sg_poly)

    if normalize:
        y = normalize_minmax(y)

    return y


def preprocess_batch(spectra_2d: np.ndarray, **kwargs) -> np.ndarray:
    """Preprocess a 2D batch of spectra (N_samples, 1392)."""
    out = np.zeros_like(spectra_2d, dtype=np.float32)
    for i in range(len(spectra_2d)):
        out[i] = preprocess_spectrum(spectra_2d[i], **kwargs)
    return out
