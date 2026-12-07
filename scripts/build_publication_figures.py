"""
Master Publication Figure Suite Builder
Executes the 6 verified modular generation scripts to output Figures 1-23:
  - scripts/generate_dataset_figures.py           -> Fig 1, 2
  - scripts/generate_parity_figure.py             -> Fig 3
  - scripts/generate_all_publication_figures.py   -> Fig 4, 5, 6, 7, 8, 9
  - scripts/generate_extra_publication_figures.py -> Fig 10, 11, 12, 13
  - scripts/generate_extra_publication_figures_pt2.py -> Fig 14, 15, 16, 17, 18
  - scripts/generate_heatmap_figures_suite.py     -> Fig 19, 20, 21, 22, 23
"""

import os
import sys
import subprocess

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_EXE = sys.executable

SCRIPTS = [
    os.path.join(REPO_DIR, "scripts", "generate_dataset_figures.py"),
    os.path.join(REPO_DIR, "scripts", "generate_parity_figure.py"),
    os.path.join(REPO_DIR, "scripts", "generate_all_publication_figures.py"),
    os.path.join(REPO_DIR, "scripts", "generate_extra_publication_figures.py"),
    os.path.join(REPO_DIR, "scripts", "generate_extra_publication_figures_pt2.py"),
    os.path.join(REPO_DIR, "scripts", "generate_heatmap_figures_suite.py"),
]

def main():
    print("=" * 80)
    print("BUILDING COMPLETE 23-FIGURE CAMERA-READY PUBLICATION SUITE")
    print("=" * 80)

    for script in SCRIPTS:
        name = os.path.basename(script)
        print(f"\n[EXEC] Running {name}...")
        res = subprocess.run([PYTHON_EXE, script], cwd=REPO_DIR, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print("[STDERR]", res.stderr)
        if res.returncode != 0:
            print(f"[ERROR] Failed executing {name}")
            sys.exit(1)

    print("\n" + "=" * 80)
    print("[SUCCESS] All 23 publication figures generated in paper/figures/images and paper/figures/pdf")
    print("=" * 80)

if __name__ == "__main__":
    main()
