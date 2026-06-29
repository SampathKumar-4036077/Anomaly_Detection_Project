"""config.py — Central configuration for Anomaly Detection Project."""
import os

# ── Directory Paths ───────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

# ── File Paths ────────────────────────────────────────────────────────────────
TEP_CSV       = os.path.join(DATA_DIR,      "TEP_Train_Test.csv")
OUTPUT_CSV    = os.path.join(DATA_DIR,      "output_with_anomalies.csv")
MODEL_A_PATH  = os.path.join(ARTIFACTS_DIR, "model_a.pth")
MODEL_B_PATH  = os.path.join(ARTIFACTS_DIR, "model_b.pth")
SCALER_PATH   = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
METADATA_PATH = os.path.join(ARTIFACTS_DIR, "metadata.json")



# ── Detection Settings ────────────────────────────────────────────────────────
TRAIN_FRAC    = 0.10            # 10 % of data used for training
TOP_K_FEATURES = 7              # top contributing features to report
