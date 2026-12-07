"""
Download real Raman spectroscopy dataset from NASA InVADER / RRUFF repository.
Saves raw and holdout datasets directly into data/raw/
"""

import os
import urllib.request
import pickle
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/denizsoysal/Raman_spectra_data/main/"

FILES = {
    "fullsup_raw.pkl": BASE_URL + "data_fully_supervised/raw/fullsup.pkl",
    "holdouttest_raw.pkl": BASE_URL + "data_fully_supervised/raw/holdouttest.pkl",
    "holdouttest_shifted_15.pkl": BASE_URL + "data_shift_experiment/holdouttest_shifted_15.pkl",
    "holdouttest_shifted_30.pkl": BASE_URL + "data_shift_experiment/holdouttest_shifted_30.pkl",
}

def download_file(filename, url):
    target_path = os.path.join(DATA_DIR, filename)
    if os.path.exists(target_path):
        print(f"[EXISTS] {filename} already present ({os.path.getsize(target_path):,} bytes)")
        return target_path
    
    print(f"[DOWNLOADING] {filename} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content = resp.read()
        with open(target_path, "wb") as f:
            f.write(content)
    print(f"[SUCCESS] Saved {filename} ({len(content):,} bytes)")
    return target_path

def inspect_dataset():
    raw_path = os.path.join(DATA_DIR, "fullsup_raw.pkl")
    with open(raw_path, "rb") as f:
        df = pickle.load(f)
    
    spectral_cols = [c for c in df.columns if c != "class"]
    classes = df["class"].value_counts()
    
    print("\n" + "="*50)
    print("DATASET SUMMARY (NASA InVADER / RRUFF)")
    print("="*50)
    print(f"Total Raw Samples: {len(df)}")
    print(f"Total Spectral Channels (Wavenumber bins): {len(spectral_cols)}")
    print(f"Total Distinct Chemical/Mineral Species: {len(classes)}")
    print("\nTop 15 Classes by Sample Count:")
    for cls_name, count in classes.head(15).items():
        print(f"  - {cls_name:<25}: {count} spectra")
    print("="*50)

if __name__ == "__main__":
    for fname, furl in FILES.items():
        download_file(fname, furl)
    inspect_dataset()
