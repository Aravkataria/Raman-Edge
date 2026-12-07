"""
Test DSP Mathematical Parity between Python (src/preprocessing.py)
and ESP32 C++ firmware (firmware/esp32_raman_classifier/raman_dsp.h).
"""

import os
import sys
import pickle
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from src.preprocessing import preprocess_spectrum, quantize_to_int8

N = 1392

G_INV_EVEN = np.array([
    [+2.5255987551e-03, -1.1769250131e-02, +1.0577149938e-02],
    [-1.1769250131e-02, +9.8720066087e-02, -1.0561989230e-01],
    [+1.0577149938e-02, -1.0561989230e-01, +1.2304650162e-01]
], dtype=np.float32)

G_INV_ODD = np.array([
    [+4.1192503014e-02, -1.4808086336e-01, +1.1618272098e-01],
    [-1.4808086336e-01, +6.3372393263e-01, -5.4140963659e-01],
    [+1.1618272098e-01, -5.4140963659e-01, +4.8657058352e-01]
], dtype=np.float32)


def c_emulator_dsp(raw_in, niter=10, threshold=6.0):
    sig = raw_in.copy().astype(np.float32)

    # 1. Despike
    diff = sig[1:] - sig[:-1]
    med_diff = np.median(diff)
    mad = np.median(np.abs(diff - med_diff))
    if mad < 1e-6:
        mad = 1e-6
    mod_z = 0.6745 * np.abs(diff - med_diff) / mad
    for i in range(len(diff)):
        if mod_z[i] > threshold:
            spike_idx = i + 1
            if 0 < spike_idx < N - 1:
                sig[spike_idx] = (sig[spike_idx - 1] + sig[spike_idx + 1]) * 0.5

    # 2. ModPoly (5th degree)
    work = sig.copy()
    c = np.zeros(6, dtype=np.float32)
    denom = 1.0 / (N - 1)
    for _ in range(niter):
        v = np.zeros(6, dtype=np.float32)
        for i in range(N):
            xi = -1.0 + 2.0 * i * denom
            x2 = xi * xi
            x3 = x2 * xi
            x4 = x2 * x2
            x5 = x4 * xi
            bi = work[i]
            v[0] += bi
            v[1] += bi * xi
            v[2] += bi * x2
            v[3] += bi * x3
            v[4] += bi * x4
            v[5] += bi * x5

        c[0] = G_INV_EVEN[0, 0]*v[0] + G_INV_EVEN[0, 1]*v[2] + G_INV_EVEN[0, 2]*v[4]
        c[2] = G_INV_EVEN[1, 0]*v[0] + G_INV_EVEN[1, 1]*v[2] + G_INV_EVEN[1, 2]*v[4]
        c[4] = G_INV_EVEN[2, 0]*v[0] + G_INV_EVEN[2, 1]*v[2] + G_INV_EVEN[2, 2]*v[4]

        c[1] = G_INV_ODD[0, 0]*v[1] + G_INV_ODD[0, 1]*v[3] + G_INV_ODD[0, 2]*v[5]
        c[3] = G_INV_ODD[1, 0]*v[1] + G_INV_ODD[1, 1]*v[3] + G_INV_ODD[1, 2]*v[5]
        c[5] = G_INV_ODD[2, 0]*v[1] + G_INV_ODD[2, 1]*v[3] + G_INV_ODD[2, 2]*v[5]

        for i in range(N):
            xi = -1.0 + 2.0 * i * denom
            pxi = c[0] + xi * (c[1] + xi * (c[2] + xi * (c[3] + xi * (c[4] + xi * c[5]))))
            if pxi < work[i]:
                work[i] = pxi

    for i in range(N):
        xi = -1.0 + 2.0 * i * denom
        fb = c[0] + xi * (c[1] + xi * (c[2] + xi * (c[3] + xi * (c[4] + xi * c[5]))))
        sub = sig[i] - fb
        sig[i] = max(sub, 0.0)

    # 3. SavGol (Order 3, Window 11, Mirror)
    sg_coeffs = np.array([
        -0.08391608,  0.02097902,  0.10256410,  0.16083916,  0.19580420,
         0.20745921,  0.19580420,  0.16083916,  0.10256410,  0.02097902,
        -0.08391608
    ], dtype=np.float32)
    temp = sig.copy()
    for i in range(N):
        s = 0.0
        for k in range(-5, 6):
            idx = i + k
            if idx < 0:
                idx = -idx
            elif idx >= N:
                idx = 2 * N - 2 - idx
            s += temp[idx] * sg_coeffs[k + 5]
        sig[i] = max(s, 0.0)

    # 4. Normalize to [0, 1] & INT8 [0, 127] (scale = 1/127, zero_point = 0)
    min_v = np.min(sig)
    max_v = np.max(sig)
    rng = max(max_v - min_v, 1e-8)
    norm = (sig - min_v) / rng
    q = np.clip(np.round(norm * 127.0), 0, 127).astype(np.int8)
    return norm, q


def test_parity():
    raw_path = os.path.join(REPO_DIR, "data", "raw", "fullsup_raw.pkl")
    with open(raw_path, "rb") as f:
        df = pickle.load(f)

    max_float_diffs = []
    int8_match_pcts = []

    n_test = min(50, len(df))
    for s_idx in range(n_test):
        raw = df.iloc[s_idx, :-1].values.astype(np.float32)
        py_float = preprocess_spectrum(raw, spike_thresh=6.0, polyorder=5, niter=10)
        py_int8 = quantize_to_int8(py_float)

        c_norm, c_int8 = c_emulator_dsp(raw, niter=10, threshold=6.0)

        diff = np.max(np.abs(py_float - c_norm))
        max_float_diffs.append(diff)
        match_pct = np.mean(py_int8 == c_int8) * 100.0
        int8_match_pcts.append(match_pct)

    avg_diff = float(np.mean(max_float_diffs))
    max_diff = float(np.max(max_float_diffs))
    avg_int8_match = float(np.mean(int8_match_pcts))

    print(f"Tested {n_test} real spectra:")
    print(f"  Average float diff : {avg_diff:.2e}")
    print(f"  Max float diff     : {max_diff:.2e}")
    print(f"  INT8 exact match   : {avg_int8_match:.2f}%")

    assert avg_int8_match >= 99.0, f"INT8 match below 99%: {avg_int8_match}%"
    assert avg_diff < 1e-3, f"Average float diff too large: {avg_diff}"
    print("[PASS] DSP Mathematical Parity Verified.")


if __name__ == "__main__":
    test_parity()
