"""
Automated Serial Monitor & Benchmark Logger for Physical ESP32 Hardware:
1. Connects to the ESP32 over USB Serial (115200 baud).
2. Sends the 'BENCH' command to initiate 1,000 real physical inference cycles.
3. Streams the live output to the console.
4. Saves the raw hardware logs to results/esp32_bench_serial_log.txt.
5. Parses Mean & Std Latency and updates results/esp32_hardware_benchmark.csv.
"""

import os
import sys
import time
import argparse
import re
import pandas as pd

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("[ERROR] pyserial is required. Install via: pip install pyserial")
    sys.exit(1)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOG_PATH = os.path.join(RESULTS_DIR, "esp32_bench_serial_log.txt")
CSV_PATH = os.path.join(RESULTS_DIR, "esp32_hardware_benchmark.csv")


def list_available_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("  No active COM ports detected. Please plug in your ESP32 via USB.")
    else:
        print("  Detected active COM ports:")
        for p in ports:
            print(f"    - {p.device}: {p.description}")


def run_serial_logger(port: str, baud: int = 115200, timeout: int = 90):
    print("=" * 65)
    print("RAMAN-EDGE: PHYSICAL ESP32 HARDWARE BENCHMARK LOGGER")
    print(f"Target Port: {port} | Baud Rate: {baud}")
    print("=" * 65)

    try:
        ser = serial.Serial(port, baudrate=baud, timeout=2.0)
    except Exception as e:
        print(f"[ERROR] Failed to open port {port}: {e}")
        list_available_ports()
        sys.exit(1)

    # Wait for ESP32 serial reset stabilization & capture boot self-test output
    captured_lines = []
    t_boot = time.time()
    while time.time() - t_boot < 3.0:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"  [ESP32] {line}")
                captured_lines.append(line)
                if "Inference Throughput" in line:
                    time.sleep(0.2)
                    while ser.in_waiting:
                        extra = ser.readline().decode("utf-8", errors="replace").strip()
                        if extra:
                            print(f"  [ESP32] {extra}")
                            captured_lines.append(extra)
                    break
        else:
            time.sleep(0.05)

    print("[SERIAL] Sending 'BENCH' command to ESP32...")
    ser.write(b"BENCH\n")
    ser.flush()

    t_start = time.time()
    benchmark_completed = False

    print("[SERIAL] Listening for hardware audit stream...\n")
    while time.time() - t_start < timeout:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line:
            print(f"  [ESP32] {line}")
            captured_lines.append(line)
            if "Simulation Parity Error" in line or "PHYSICAL BENCHMARK RESULTS" in line:
                benchmark_completed = True
        elif benchmark_completed:
            # Give a brief moment to finish printing trailing lines
            time.sleep(1.0)
            while ser.in_waiting:
                trailing = ser.readline().decode("utf-8", errors="replace").strip()
                if trailing:
                    print(f"  [ESP32] {trailing}")
                    captured_lines.append(trailing)
            break

    ser.close()

    # Save raw log file
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(captured_lines))
    print(f"\n[SAVED] Raw serial log written to: {LOG_PATH}")

    # Parse physical latency metrics (CNN + DSP stages)
    mean_match = None
    std_match = None
    despike_us = None
    base_us = None
    sg_us = None
    cnn_us = None
    e2e_us = None
    for l in captured_lines:
        if "Mean Despike Latency" in l:
            m = re.search(r"\(([0-9.]+)\s*us\)", l)
            if m: despike_us = float(m.group(1))
        if "Mean Baseline Latency" in l:
            m = re.search(r"\(([0-9.]+)\s*us\)", l)
            if m: base_us = float(m.group(1))
        if "Mean SavGol+Norm Latency" in l:
            m = re.search(r"\(([0-9.]+)\s*us\)", l)
            if m: sg_us = float(m.group(1))
        if "Mean Physical Latency" in l:
            m = re.search(r":\s*([0-9.]+)\s*ms\s*\(([0-9.]+)\s*us\)", l)
            if m:
                mean_match = float(m.group(1))
                cnn_us = float(m.group(2))
        if "Mean E2E Pipeline Latency" in l:
            m = re.search(r"\(([0-9.]+)\s*us\)", l)
            if m: e2e_us = float(m.group(1))
        if "Latency Standard Deviation" in l:
            m = re.search(r":\s*\+-\s*([0-9.]+)\s*ms", l)
            if m:
                std_match = float(m.group(1))

    if mean_match is not None and std_match is not None:
        physical_val = f"{mean_match:.2f} ± {std_match:.2f}"
        print(f"\n[PARSED] Physical Inference Latency: {physical_val} ms")
        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            if "Model_Architecture" in df.columns:
                df.loc[df["Model_Architecture"].str.contains("Tiny 1D-CNN", na=False), "Inference_Latency_ms_Physical"] = physical_val
            elif "Model" in df.columns:
                mask = df["Model"].str.contains("Tiny 1D-CNN", na=False)
                df.loc[mask, "Physical_Latency_ms"] = round(mean_match, 2)
                df["Physical_Latency_Std_ms"] = df["Physical_Latency_Std_ms"].astype(object)
                df.loc[mask, "Physical_Latency_Std_ms"] = round(std_match, 2)
                df.loc[mask, "Physical_Throughput_scans_per_sec"] = round(1000.0 / mean_match, 1)
                df.loc[mask, "Active_Energy_mJ_per_scan"] = round((mean_match / 1000.0) * 257.4, 2)
            df.to_csv(CSV_PATH, index=False)
            print(f"[UPDATED] {CSV_PATH} updated with physical hardware measurement!")

        if all(v is not None for v in (despike_us, base_us, sg_us, cnn_us, e2e_us)):
            bd_path = os.path.join(RESULTS_DIR, "esp32_pipeline_breakdown.csv")
            rows = [
                ("Cosmic Ray Despiking", "DSP (Whitaker-Hayes Modified Z-Score)", despike_us),
                ("Fluorescence Baseline Removal", "DSP (5th-Order ModPoly 10 Iterations)", base_us),
                ("Savitzky-Golay & INT8 Normalization", "DSP (Window 11 Degree 3 + [0,127] Scale)", sg_us),
                ("INT8 1D-CNN Inference", "Fixed-Point Neural Network (3 Conv + 2 FC)", cnn_us),
                ("Total In-Situ Analysis Pipeline", "End-to-End Edge Execution (1000-Run Mean)", e2e_us),
            ]
            bd_df = pd.DataFrame([
                {
                    "Stage": s,
                    "Stage_Type": st,
                    "Latency_us": round(u, 1),
                    "Latency_ms": round(u / 1000.0, 2),
                    "Percentage_Total_Time": round((u / e2e_us) * 100.0, 2),
                    "Hardware_Target": "ESP32-D0WD-V3 Xtensa LX6 @ 240 MHz",
                }
                for s, st, u in rows
            ])
            bd_df.to_csv(bd_path, index=False)
            print(f"[UPDATED] {bd_path} updated from 1,000-run physical BENCH!")
    else:
        print("\n[NOTE] Could not parse physical numbers automatically. Check raw log file.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record Physical ESP32 Hardware Benchmark over Serial")
    parser.add_argument("--port", type=str, default="", help="Active COM port (e.g. COM3, COM4, /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    args = parser.parse_args()

    if not args.port:
        print("[INFO] No port specified. Scanning available COM ports...")
        list_available_ports()
        print("\nUsage example: python scripts/record_esp32_serial.py --port COM3")
    else:
        run_serial_logger(args.port, args.baud)
