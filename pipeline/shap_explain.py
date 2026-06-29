"""
shap_explain.py — Feature attribution using SHAP (KernelExplainer)

Returns per-feature importance scores for a selected time-window.
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.mlp_autoencoder import MLPAutoencoder
from pipeline.train import build_windows
import config


def get_shap_values(row_index: int) -> list:
    """Compute SHAP feature importance for the window ending at row_index.

    Returns list of dicts: [{"feature": str, "shap": float}, ...]
    sorted by importance descending (top 15 features).
    """
    # Load artifacts
    with open(config.METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)

    W             = meta["window_size"]
    feature_names = meta["feature_names"]
    D             = len(feature_names)
    input_dim     = meta["input_dim"]
    hr            = meta["hidden_ratio"]

    scaler = joblib.load(config.SCALER_PATH)

    df = pd.read_csv(config.TEP_CSV)
    df[feature_names] = df[feature_names].ffill().bfill()
    X_all = scaler.transform(df[feature_names]).astype(np.float32)

    Xw = build_windows(X_all, W)
    if len(Xw) == 0:
        return []

    # Load Model A
    model_a = MLPAutoencoder(input_dim, hr)
    model_a.load_state_dict(
        torch.load(config.MODEL_A_PATH, map_location="cpu", weights_only=True)
    )
    model_a.eval()

    # Wrap as reconstruction-error function for SHAP
    def model_fn(x_flat: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t    = torch.FloatTensor(x_flat.astype(np.float32))
            out  = model_a(t).numpy()
        return ((out - x_flat) ** 2).mean(axis=1).reshape(-1, 1)

    # Select target window
    win_idx = max(0, min(row_index - W + 1, len(Xw) - 1))
    target  = Xw[win_idx: win_idx + 1]

    # Background: 10 k-means centroids from up to 200 windows
    bg_data  = Xw[: min(200, len(Xw))]
    n_kmeans = min(10, len(bg_data))
    background = shap.kmeans(bg_data, n_kmeans)

    explainer  = shap.KernelExplainer(model_fn, background)
    shap_vals  = explainer.shap_values(target, nsamples=50, silent=True)

    # shap_vals: list of 1 array of shape (1, input_dim)
    sv = np.abs(shap_vals[0]).reshape(W, D).mean(axis=0)   # average over timesteps
    sv_norm = sv / (sv.sum() + 1e-12)

    order = np.argsort(sv_norm)[::-1][:15]
    return [{"feature": feature_names[i], "shap": float(sv_norm[i])} for i in order]
