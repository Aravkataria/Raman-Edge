#!/usr/bin/env python3
"""
evaluate_physical_esp32_hil.py
Hardware-in-the-Loop (HIL) Physical ESP32 Evaluation Runner.
Wrapper forwarding to evaluate_on_chip_serial.py for physical USB UART streaming.
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_SCRIPT = os.path.join(SCRIPT_DIR, "evaluate_on_chip_serial.py")

if __name__ == "__main__":
    import subprocess
    cmd = [sys.executable, TARGET_SCRIPT] + sys.argv[1:]
    sys.exit(subprocess.call(cmd))
