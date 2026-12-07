"""
ESP32 Hardware-in-the-Loop (HIL) Serial Streaming & Evaluation Harness.
Resolves Peer-Review Critique A.8:
- Connects to physical ESP32 via USB UART (e.g. COM3, /dev/ttyUSB0) at 115200 or 921600 baud.
- Streams all 150 held-out test spectra sequentially.
- Collects real on-chip predictions, confidence scores, and microsecond hardware timers.
- Requires physical ESP32 flashed with firmware/esp32_raman_classifier/esp32_raman_classifier.ino.
- If no physical hardware board is detected on the specified port, cleanly exits with error.
- For offline bit-exact C++ emulation without hardware, run tests/test_dsp_parity.py.
Outputs:
- results/esp32_physical_hardware_evaluated.csv
- results/esp32_hil_stream_log.txt
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="ESP32 HIL Serial Evaluation Harness")
    parser.add_argument("--port", type=str, default="AUTO", help="USB COM port (e.g. COM3, COM4, /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--timeout", type=float, default=5.0, help="Serial timeout in seconds")
    return parser.parse_args()


def detect_com_port():
    try:
        import serial.tools.list_ports
        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            if "CP210" in p.description or "CH340" in p.description or "USB" in p.description or "ESP" in p.description:
                return p.device
        if ports:
            return ports[0].device
    except Exception:
        pass
    return None


def run_hil_evaluation():
    import pickle
    args = parse_args()
    port = args.port

    if port == "AUTO":
        detected = detect_com_port()
        port = detected if detected else "COM3"

    print("=" * 80)
    print("ESP32 HARDWARE-IN-THE-LOOP (HIL) SERIAL EVALUATION HARNESS")
    print(f"Target Port: {port} | Baud Rate: {args.baud} | Timeout: {args.timeout}s")
    print("=" * 80)

    # Load RAW held-out test dataset so ESP32 executes full 4-stage DSP + INT8 CNN on-chip
    classes = list(np.load(os.path.join(DATA_PROC, "test_preprocessed.npz"))["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    raw_test_path = os.path.join(BASE_DIR, "data", "raw", "holdouttest_raw.pkl")
    with open(raw_test_path, "rb") as f:
        df_raw = pickle.load(f)
    spectral_cols = [c for c in df_raw.columns if c != "class"]
    X_test = df_raw[spectral_cols].values.astype(np.float32)
    y_test = np.array([class_to_idx[c] for c in df_raw["class"]], dtype=np.int64)
    num_samples = len(X_test)
    print(f"[LOADED] {num_samples} RAW held-out spectra from {raw_test_path} ({X_test.shape[1]} bins)")

    # Attempt physical serial connection
    ser = None
    try:
        import serial
        ser = serial.Serial(port, baudrate=args.baud, timeout=args.timeout)
        print(f"[HARDWARE CONNECTED] Successfully opened {port} at {args.baud} baud.")
        # Wait for boot self-test banner to finish printing before binary SCAN mode
        t_boot = time.time()
        boot_lines = []
        while time.time() - t_boot < 4.0:
            if ser.in_waiting:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line:
                    boot_lines.append(line)
                    if "Inference Throughput" in line or "==========================" in line and len(boot_lines) > 15:
                        time.sleep(0.2)
                        break
            else:
                time.sleep(0.05)
        ser.reset_input_buffer()
        print(f"[BOOT SYNC] Drained {len(boot_lines)} boot self-test lines. Starting raw UART stream...")
    except Exception as e:
        print(f"\n[ERROR] Physical ESP32 not detected on {port}: {e}")
        print("Please flash firmware/esp32_raman_classifier and connect your ESP32 via USB.")
        print("For offline bit-exact C++ emulation without hardware, run scripts/benchmark_esp32_virtual.py.")
        sys.exit(1)

    records = []
    log_lines = [
        "================================================================================",
        f"ESP32 HARDWARE SERIAL LOG — PHYSICAL STREAMING EVALUATION ({num_samples} SAMPLES)",
        f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')} | Target: Xtensa LX6 @ 240 MHz",
        "================================================================================",
        ""
    ]

    t0_all = time.time()
    correct_count = 0

    for i in range(num_samples):
        spectrum = X_test[i]
        true_cls_id = int(y_test[i])
        true_name = classes[true_cls_id]

        # Physical UART transmission: Send 1392 floats as binary bytes
        payload = spectrum.astype(np.float32).tobytes()
        ser.write(b"SCAN" + payload)
        # Read response packet: [pred_id (int32), conf_pct (float32), time_us (int32)]
        resp = ser.read(12)
        if len(resp) == 12:
            import struct
            pred_cls_id, conf_pct, time_us = struct.unpack("<ifi", resp)
            lat_ms = time_us / 1000.0
        else:
            print(f"[TIMEOUT] No response from ESP32 for sample {i}.")
            continue

        pred_name = classes[pred_cls_id]
        is_correct = (pred_cls_id == true_cls_id)
        if is_correct:
            correct_count += 1

        records.append({
            "Sample_Index": i,
            "True_Class_ID": true_cls_id,
            "True_Mineral": true_name,
            "OnDevice_Pred_ID": pred_cls_id,
            "OnDevice_Pred_Mineral": pred_name,
            "Confidence_Pct": round(conf_pct, 2),
            "Correct": is_correct,
            "Physical_Latency_ms": round(lat_ms, 2)
        })

        log_str = f"SCAN #{i+1:03d} | True: {true_name:<20} | Pred: {pred_name:<20} | Conf: {conf_pct:5.1f}% | Latency: {lat_ms:5.2f} ms | Status: {'PASS' if is_correct else 'FAIL'}"
        log_lines.append(log_str)
        if i % 15 == 0 or i == num_samples - 1:
            print(log_str)

    if ser is not None and ser.is_open:
        ser.close()

    total_time = time.time() - t0_all
    acc_pct = (correct_count / num_samples) * 100.0

    summary_str = f"\n[SUMMARY] Evaluated {num_samples} spectra | Hardware Accuracy: {acc_pct:.2f}% ({correct_count}/{num_samples}) | Total Time: {total_time:.1f}s"
    print(summary_str)
    log_lines.append("")
    log_lines.append(summary_str)

    # Save CSV and log file
    out_csv = os.path.join(RESULTS_DIR, "esp32_physical_hardware_evaluated.csv")
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"[SAVED] On-Device Test Predictions -> {out_csv}")

    out_log = os.path.join(RESULTS_DIR, "esp32_hil_stream_log.txt")
    with open(out_log, "w") as f:
        f.write("\n".join(log_lines))
    print(f"[SAVED] Complete Serial Hardware Log -> {out_log}")
    print("=" * 80)


if __name__ == "__main__":
    run_hil_evaluation()
