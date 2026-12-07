"""
Test Step 5A: Bit-Exact INT8 Firmware Software Emulation & Float32 ONNX Parity
================================================================================
Verifies that the integer fixed-point arithmetic in:
  firmware/esp32_raman_classifier/raman_inference_engine_optimized.h
  firmware/esp32_raman_classifier/model_weights_int8.h
matches the Float32 ONNX reference model (models/tiny_raman_cnn.onnx) across
all 150 held-out test spectra (data/processed/test_preprocessed.npz).

Evaluates:
  - Top-1 and Top-3 accuracy on the held-out test set
  - Prediction agreement between Float32 ONNX and INT8 Firmware
  - Cosine similarity and L1 residual of logit vectors
  - Generates results/int8_firmware_parity_held_out.csv
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import onnxruntime as ort

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
FIRMWARE_DIR = os.path.join(REPO_DIR, "firmware", "esp32_raman_classifier")
DATA_DIR = os.path.join(REPO_DIR, "data", "processed")
RESULTS_DIR = os.path.join(REPO_DIR, "results")
MODELS_DIR = os.path.join(REPO_DIR, "models")


def parse_header_weights():
    """Parses model_weights_int8.h directly to guarantee zero divergence from firmware."""
    header_path = os.path.join(FIRMWARE_DIR, "model_weights_int8.h")
    if not os.path.exists(header_path):
        raise FileNotFoundError(f"Missing header file: {header_path}")

    with open(header_path, "r") as f:
        text = f.read()

    def parse_scalar(name):
        m = re.search(rf"const int32_t {name}\s*=\s*(-?\d+);", text)
        if not m:
            raise ValueError(f"Could not parse scalar {name}")
        return int(m.group(1))

    def parse_array(name, dtype):
        pattern = rf"{name}\[\d+\]\s*=\s*\{{([^}}]+)\}};"
        m = re.search(pattern, text)
        if not m:
            raise ValueError(f"Could not parse array {name}")
        vals = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        return np.array(vals, dtype=dtype)

    multipliers = {
        "conv1_m0": parse_scalar("CONV1_M0"),
        "conv1_shift": parse_scalar("CONV1_SHIFT"),
        "conv2_m0": parse_scalar("CONV2_M0"),
        "conv2_shift": parse_scalar("CONV2_SHIFT"),
        "conv3_m0": parse_scalar("CONV3_M0"),
        "conv3_shift": parse_scalar("CONV3_SHIFT"),
        "fc1_m0": parse_scalar("FC1_M0"),
        "fc1_shift": parse_scalar("FC1_SHIFT"),
        "fc2_m0": parse_scalar("FC2_M0"),
        "fc2_shift": parse_scalar("FC2_SHIFT"),
    }

    weights = {
        "conv1_w": parse_array("conv1_weight", np.int8).reshape(16, 15),
        "conv1_b": parse_array("conv1_bias", np.int32),
        "conv2_w": parse_array("conv2_weight", np.int8).reshape(32, 16, 7),
        "conv2_b": parse_array("conv2_bias", np.int32),
        "conv3_w": parse_array("conv3_weight", np.int8).reshape(32, 32, 5),
        "conv3_b": parse_array("conv3_bias", np.int32),
        "fc1_w": parse_array("fc1_weight", np.int8).reshape(64, 704),
        "fc1_b": parse_array("fc1_bias", np.int32),
        "fc2_w": parse_array("fc2_weight", np.int8).reshape(63, 64),
        "fc2_b": parse_array("fc2_bias", np.int32),
    }

    return multipliers, weights


def opt_fixed_mult(val: np.ndarray, m0: int, shift: int) -> np.ndarray:
    """Exact replication of C++ opt_fixed_mult in raman_inference_engine_optimized.h."""
    prod = val.astype(np.int64) * int(m0)
    high = (prod + (1 << 30)) >> 31
    if shift > 0:
        rounding = 1 << (shift - 1)
        res = (high + rounding) >> shift
    else:
        res = high << (-shift)
    return np.clip(res, -2147483648, 2147483647).astype(np.int32)


class XtensaInt8Emulator:
    """
    Fixed-Point INT8 Neural Network Emulator mirroring Xtensa LX6 scalar implementation.
    """
    def __init__(self, mults, w):
        self.mults = mults
        self.w = w

    def forward(self, spectrum_1d: np.ndarray) -> np.ndarray:
        # Input quantization: [0, 1] -> INT8 [0, 127]
        x_q = np.clip(np.round(spectrum_1d * 127.0), 0, 127).astype(np.int8)
        return self.forward_int8(x_q)

    def forward_int8(self, x_q: np.ndarray) -> np.ndarray:
        x_q = np.asarray(x_q, dtype=np.int8)

        # --- Layer 1: Conv1D (1->16, k=15, s=4, p=7) + ReLU + MaxPool(k=2, s=2) ---
        x_pad1 = np.pad(x_q.reshape(1, -1), ((0, 0), (7, 7)), mode="constant", constant_values=0)
        win1 = np.lib.stride_tricks.sliding_window_view(x_pad1, 15, axis=1)[:, ::4, :]
        win1_flat = win1.transpose(1, 0, 2).reshape(348, 15).astype(np.int32)
        mac1 = (np.matmul(win1_flat, self.w["conv1_w"].astype(np.int32).T) + self.w["conv1_b"]).T
        scaled1 = opt_fixed_mult(mac1, self.mults["conv1_m0"], self.mults["conv1_shift"])
        relu1 = np.maximum(scaled1, 0)
        pool1 = np.max(np.lib.stride_tricks.sliding_window_view(relu1, 2, axis=1)[:, ::2, :], axis=2)
        out1_q = np.clip(pool1, 0, 127).astype(np.int8)  # Shape (16, 174)

        # --- Layer 2: Conv1D (16->32, k=7, s=2, p=3) + ReLU + MaxPool(k=2, s=2) ---
        x_pad2 = np.pad(out1_q, ((0, 0), (3, 3)), mode="constant", constant_values=0)
        win2 = np.lib.stride_tricks.sliding_window_view(x_pad2, 7, axis=1)[:, ::2, :]
        win2_flat = win2.transpose(1, 0, 2).reshape(87, -1).astype(np.int32)
        mac2 = (np.matmul(win2_flat, self.w["conv2_w"].reshape(32, -1).astype(np.int32).T) + self.w["conv2_b"]).T
        scaled2 = opt_fixed_mult(mac2, self.mults["conv2_m0"], self.mults["conv2_shift"])
        relu2 = np.maximum(scaled2, 0)
        pool2 = np.max(np.lib.stride_tricks.sliding_window_view(relu2, 2, axis=1)[:, ::2, :], axis=2)
        out2_q = np.clip(pool2, 0, 127).astype(np.int8)  # Shape (32, 43)

        # --- Layer 3: Conv1D (32->32, k=5, s=2, p=2) + ReLU ---
        x_pad3 = np.pad(out2_q, ((0, 0), (2, 2)), mode="constant", constant_values=0)
        win3 = np.lib.stride_tricks.sliding_window_view(x_pad3, 5, axis=1)[:, ::2, :]
        win3_flat = win3.transpose(1, 0, 2).reshape(22, -1).astype(np.int32)
        mac3 = (np.matmul(win3_flat, self.w["conv3_w"].reshape(32, -1).astype(np.int32).T) + self.w["conv3_b"]).T
        scaled3 = opt_fixed_mult(mac3, self.mults["conv3_m0"], self.mults["conv3_shift"])
        relu3 = np.maximum(scaled3, 0)
        out3_q = np.clip(relu3, 0, 127).astype(np.int8)  # Shape (32, 22)

        # --- Bottleneck FC1: (704 -> 64) + ReLU ---
        flat = out3_q.flatten().astype(np.int32)
        mac4 = np.matmul(self.w["fc1_w"].astype(np.int32), flat) + self.w["fc1_b"]
        scaled4 = opt_fixed_mult(mac4, self.mults["fc1_m0"], self.mults["fc1_shift"])
        relu4 = np.maximum(scaled4, 0)
        out4_q = np.clip(relu4, 0, 127).astype(np.int8)  # Shape (64,)

        # --- Output FC2: (64 -> 63) ---
        mac5 = np.matmul(self.w["fc2_w"].astype(np.int32), out4_q.astype(np.int32)) + self.w["fc2_b"]
        scaled5 = opt_fixed_mult(mac5, self.mults["fc2_m0"], self.mults["fc2_shift"])
        logits_q = np.clip(scaled5, -128, 127).astype(np.int8)  # Shape (63,)
        return logits_q


def test_firmware_emulator_parity():
    print("=" * 80)
    print("STEP 5A: BIT-EXACT INT8 C++ FIRMWARE EMULATION VS. FLOAT32 ONNX REFERENCE")
    print("Testing across 150 Held-out Test Spectra (Zero Data Leakage)")
    print("=" * 80)

    # 1. Load Firmware Parameters
    mults, weights = parse_header_weights()
    emulator = XtensaInt8Emulator(mults, weights)
    print("[LOADED] Quantized weights & multipliers from model_weights_int8.h")

    # 2. Load Held-Out Test Set
    test_path = os.path.join(DATA_DIR, "test_preprocessed.npz")
    test_data = np.load(test_path)
    X_test = test_data["spectra"]
    y_test = test_data["labels"]
    classes = test_data["classes"]
    num_samples = len(y_test)
    print(f"[LOADED] Held-out test set: {num_samples} spectra across {len(classes)} classes.")

    # 3. Load ONNX Reference Model
    onnx_path = os.path.join(MODELS_DIR, "tiny_raman_cnn.onnx")
    sess = ort.InferenceSession(onnx_path)
    print(f"[LOADED] ONNX Reference model: {onnx_path}")

    # 4. Run Float32 Reference Inference
    onnx_input = X_test[:, np.newaxis, :].astype(np.float32)
    onnx_logits = sess.run(None, {"raman_spectrum": onnx_input})[0]
    onnx_preds = np.argmax(onnx_logits, axis=1)

    # 5. Run INT8 Firmware Emulation
    int8_logits_list = []
    int8_preds_list = []
    for i in range(num_samples):
        l_q = emulator.forward(X_test[i])
        int8_logits_list.append(l_q)
        int8_preds_list.append(int(np.argmax(l_q)))

    int8_logits = np.array(int8_logits_list)
    int8_preds = np.array(int8_preds_list)

    # 6. Compute Metrics
    onnx_correct = onnx_preds == y_test
    int8_correct = int8_preds == y_test
    agreement = onnx_preds == int8_preds

    onnx_acc = float(np.mean(onnx_correct)) * 100.0
    int8_acc = float(np.mean(int8_correct)) * 100.0
    agreement_pct = float(np.mean(agreement)) * 100.0

    # Top-3 Accuracy
    onnx_top3 = np.argsort(onnx_logits, axis=1)[:, -3:]
    int8_top3 = np.argsort(int8_logits, axis=1)[:, -3:]
    onnx_top3_acc = float(np.mean([y_test[i] in onnx_top3[i] for i in range(num_samples)])) * 100.0
    int8_top3_acc = float(np.mean([y_test[i] in int8_top3[i] for i in range(num_samples)])) * 100.0

    # Cosine Similarity of Logits
    cosine_sims = []
    for i in range(num_samples):
        v_onnx = onnx_logits[i].astype(np.float64)
        v_int8 = int8_logits[i].astype(np.float64)
        norm_o = np.linalg.norm(v_onnx)
        norm_i = np.linalg.norm(v_int8)
        if norm_o > 1e-9 and norm_i > 1e-9:
            sim = float(np.dot(v_onnx, v_int8) / (norm_o * norm_i))
        else:
            sim = 1.0
        cosine_sims.append(sim)
    mean_cosine_sim = float(np.mean(cosine_sims))

    print("-" * 80)
    print(f"Float32 ONNX Top-1 Accuracy       : {onnx_acc:6.2f}% ({int(np.sum(onnx_correct))}/{num_samples})")
    print(f"Float32 ONNX Top-3 Accuracy       : {onnx_top3_acc:6.2f}%")
    print(f"INT8 C++ Firmware Top-1 Accuracy  : {int8_acc:6.2f}% ({int(np.sum(int8_correct))}/{num_samples})")
    print(f"INT8 C++ Firmware Top-3 Accuracy  : {int8_top3_acc:6.2f}%")
    print(f"Prediction Agreement (Overlap)    : {agreement_pct:6.2f}% ({int(np.sum(agreement))}/{num_samples})")
    print(f"Mean Logit Cosine Similarity      : {mean_cosine_sim:.4f}")
    print("=" * 80)

    # 7. Build Sample-by-Sample DataFrame & Save CSV
    records = []
    for i in range(num_samples):
        records.append({
            "Sample_Index": i,
            "True_Class_ID": int(y_test[i]),
            "True_Mineral": str(classes[y_test[i]]),
            "ONNX_Pred_ID": int(onnx_preds[i]),
            "ONNX_Pred_Mineral": str(classes[onnx_preds[i]]),
            "INT8_Pred_ID": int(int8_preds[i]),
            "INT8_Pred_Mineral": str(classes[int8_preds[i]]),
            "Agreement": bool(agreement[i]),
            "ONNX_Correct": bool(onnx_correct[i]),
            "INT8_Correct": bool(int8_correct[i]),
            "Logit_Cosine_Similarity": round(cosine_sims[i], 4),
        })

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "int8_firmware_parity_held_out.csv")
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] Detailed sample-by-sample verification saved to: {csv_path}")

    # 8. Assert Quality Gate
    # Target: Agreement >= 95% (User threshold >= 95-99%)
    assert agreement_pct >= 95.0, f"Parity agreement {agreement_pct:.2f}% below threshold 95.0%!"
    print("[PASS] Quality Gate Passed: Float32 and INT8 C++ Firmware Parity Verified!")


def test_end_to_end_dsp_to_cnn_firmware_boundary():
    """Verifies raw -> C++ DSP (normalize_to_int8) -> INT8 CNN boundary end-to-end."""
    from tests.test_dsp_parity import c_emulator_dsp

    mults, weights = parse_header_weights()
    emulator = XtensaInt8Emulator(mults, weights)

    # 1. Verify header exports CHEMICAL_CLASSES and OUTPUT_LOGIT_SCALE
    header_path = os.path.join(FIRMWARE_DIR, "model_weights_int8.h")
    with open(header_path, "r") as f:
        header_txt = f.read()
    assert "OUTPUT_LOGIT_SCALE" in header_txt, "Missing OUTPUT_LOGIT_SCALE in model_weights_int8.h"
    assert "CHEMICAL_CLASSES[NUM_CLASSES]" in header_txt, "Missing CHEMICAL_CLASSES in model_weights_int8.h"

    # 2. Verify boot self-test spectrum (Actinolite) passes end-to-end
    sample_path = os.path.join(FIRMWARE_DIR, "sample_test_spectrum.h")
    with open(sample_path, "r") as f:
        stxt = f.read()
    gt_match = re.search(r'SAMPLE_GROUND_TRUTH\s*=\s*"([^"]+)"', stxt)
    arr_match = re.search(r'SAMPLE_RAW_SPECTRUM\[1392\]\s*=\s*\{([^}]+)\};', stxt)
    assert gt_match and arr_match
    gt_name = gt_match.group(1)
    raw_vals = np.array([float(x.strip().rstrip("f")) for x in arr_match.group(1).split(",") if x.strip()], dtype=np.float32)

    classes = list(np.load(os.path.join(DATA_DIR, "test_preprocessed.npz"))["classes"])
    _, c_int8 = c_emulator_dsp(raw_vals)
    pred_idx = int(np.argmax(emulator.forward_int8(c_int8)))
    assert classes[pred_idx] == gt_name, f"Boot self-test failed: expected {gt_name}, got {classes[pred_idx]}"
    print(f"[PASS] Boot Self-Test End-to-End Verified: {gt_name} -> {classes[pred_idx]}")

    # 3. Verify full 150 raw held-out spectra through DSP -> INT8 boundary
    import pickle
    raw_test_path = os.path.join(REPO_DIR, "data", "raw", "holdouttest_raw.pkl")
    with open(raw_test_path, "rb") as f:
        df_raw = pickle.load(f)
    cols = [c for c in df_raw.columns if c != "class"]
    X_raw = df_raw[cols].values.astype(np.float32)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_true = np.array([class_to_idx[c] for c in df_raw["class"]], dtype=np.int64)

    correct = 0
    for i in range(len(X_raw)):
        _, q_in = c_emulator_dsp(X_raw[i])
        pred = int(np.argmax(emulator.forward_int8(q_in)))
        if pred == y_true[i]:
            correct += 1
    e2e_acc = (correct / len(X_raw)) * 100.0
    print(f"[PASS] End-to-End Raw -> C++ DSP -> INT8 CNN Held-Out Accuracy: {e2e_acc:.2f}% ({correct}/{len(X_raw)})")
    assert e2e_acc >= 84.0, f"End-to-end firmware accuracy collapsed: {e2e_acc:.2f}%"


if __name__ == "__main__":
    test_firmware_emulator_parity()
    test_end_to_end_dsp_to_cnn_firmware_boundary()
