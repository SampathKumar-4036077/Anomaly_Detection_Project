"""
download_data.py — Download the TEP dataset from the blueprint GitHub repo.
Run this once before training:  python download_data.py
"""

import os
import sys

import requests

DATASET_URL = (
    "https://raw.githubusercontent.com/Atchayaaruna/"
    "Multivariate-Time-Series-Anomaly-Detection/main/"
    "81ce1f00-c3f4-4baa-9b57-006fad1875adTEP_Train_Test.csv"
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEST     = os.path.join(DATA_DIR, "TEP_Train_Test.csv")


def download():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DEST):
        print(f"✅  Dataset already exists: {DEST}")
        return

    print(f"⬇️   Downloading TEP dataset …")
    response = requests.get(DATASET_URL, timeout=120)
    response.raise_for_status()

    with open(DEST, "wb") as f:
        f.write(response.content)

    size_kb = os.path.getsize(DEST) // 1024
    print(f"✅  Saved {size_kb} KB → {DEST}")


if __name__ == "__main__":
    download()
