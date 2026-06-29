"""
detect.py — Anomaly scoring pipeline

Loads trained models → builds sliding windows → computes MSE →
maps to 0-100 score → identifies top contributing features → saves CSV.
"""

import os
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.mlp_autoencoder import MLPAutoencoder, ShallowMLPAutoencoder
from pipeline.train import build_windows
import config


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_artifacts(model_choice: str = "both"):
    """Return (model_a_or_None, model_b_or_None, scaler, meta)."""
    if not os.path.exists(config.METADATA_PATH):
        raise FileNotFoundError("No metadata found. Run training first.")

    with open(config.METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)

    scaler    = joblib.load(config.SCALER_PATH)
    input_dim = meta["input_dim"]
    hr        = meta["hidden_ratio"]

    model_a = None
    model_b = None

    if model_choice in ("A", "both") and os.path.exists(config.MODEL_A_PATH):
        model_a = MLPAutoencoder(input_dim, hr)
        model_a.load_state_dict(
            torch.load(config.MODEL_A_PATH, map_location="cpu", weights_only=True)
        )
        model_a.eval()

    if model_choice in ("B", "both") and os.path.exists(config.MODEL_B_PATH):
        model_b = ShallowMLPAutoencoder(input_dim, hr)
        model_b.load_state_dict(
            torch.load(config.MODEL_B_PATH, map_location="cpu", weights_only=True)
        )
        model_b.eval()

    return model_a, model_b, scaler, meta


# ── Scoring ───────────────────────────────────────────────────────────────────

def compute_scores(model: torch.nn.Module, X_windows: np.ndarray):
    """Return (scores_0_100, mse, recon) for all windows."""
    with torch.no_grad():
        recon = model(torch.FloatTensor(X_windows)).numpy()

    mse = ((recon - X_windows) ** 2).mean(axis=1)
    mse += np.random.uniform(1e-8, 1e-6, size=mse.shape)   # avoid ties

    ranks  = rankdata(mse, method="max")
    scores = (ranks - 1) / (len(mse) - 1 + 1e-9) * 100.0

    if np.nanmax(scores) < 30:          # all-normal adjustment
        scores = scores / 100.0 * 20.0

    return scores, mse, recon


def feature_contributions(X_windows, recon_windows, W, D, feature_names):
    """Return (contrib matrix, list of top-feature name lists)."""
    X_3d = X_windows.reshape(-1, W, D)
    R_3d = recon_windows.reshape(-1, W, D)

    per_feat = np.abs(R_3d - X_3d).mean(axis=1)            # (Nw, D)
    contrib  = per_feat / (per_feat.sum(axis=1, keepdims=True) + 1e-12)

    top_names = []
    for row in contrib:
        idx = np.argsort(row)[::-1][: config.TOP_K_FEATURES]
        top_names.append([feature_names[j] for j in idx])

    return contrib, top_names


# ── Main entry ────────────────────────────────────────────────────────────────

def run_detection(model_choice: str = "both") -> pd.DataFrame:
    """Score all rows and save output CSV. Returns scored DataFrame."""
    model_a, model_b, scaler, meta = load_artifacts(model_choice)

    W             = meta["window_size"]
    feature_names = meta["feature_names"]
    D             = len(feature_names)

    df = pd.read_csv(config.TEP_CSV)
    df[feature_names] = df[feature_names].ffill().bfill()
    X_all = scaler.transform(df[feature_names]).astype(np.float32)

    Xw    = build_windows(X_all, W)
    Nw    = len(Xw)
    n_rows = len(df)
    print(f"\n\U0001f50d  Scoring {Nw} windows over {n_rows} rows …")

    # Score selected model(s)
    scores_a = np.full(Nw, np.nan)
    scores_b = np.full(Nw, np.nan)
    recon_for_contrib = Xw  # fallback

    if model_a is not None:
        scores_a, _, recon_a = compute_scores(model_a, Xw)
        recon_for_contrib = recon_a
    if model_b is not None:
        scores_b, _, recon_b = compute_scores(model_b, Xw)
        if model_a is None:
            recon_for_contrib = recon_b

    _, top_names = feature_contributions(Xw, recon_for_contrib, W, D, feature_names)

    # Map windows back to rows
    out_a   = np.full(n_rows, np.nan)
    out_b   = np.full(n_rows, np.nan)
    out_top = [[""] * config.TOP_K_FEATURES for _ in range(n_rows)]

    for i in range(Nw):
        r          = i + W - 1
        out_a[r]   = scores_a[i]
        out_b[r]   = scores_b[i]
        out_top[r] = top_names[i]

    df_out = df.copy()
    df_out["anomaly_score_model_a"] = out_a
    df_out["anomaly_score_model_b"] = out_b
    for k in range(config.TOP_K_FEATURES):
        df_out[f"top_feature_{k + 1}"] = [row[k] for row in out_top]

    os.makedirs(config.DATA_DIR, exist_ok=True)
    df_out.to_csv(config.OUTPUT_CSV, index=False)
    print(f"✅  Output CSV → {config.OUTPUT_CSV}")
    return df_out
