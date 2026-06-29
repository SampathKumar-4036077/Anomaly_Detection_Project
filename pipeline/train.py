"""
train.py — Training pipeline for both MLP Autoencoders (PyTorch)

Window size and epochs are ALWAYS passed as arguments — no hardcoded defaults.
"""

import os
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.mlp_autoencoder import MLPAutoencoder, ShallowMLPAutoencoder
import config


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_numeric_columns(df: pd.DataFrame) -> list:
    """Return all numeric sensor columns, excluding time/index columns."""
    exclude = {"timestamp", "time", "date", "datetime", "index"}
    cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c.lower() not in exclude
    ]
    if not cols:
        raise RuntimeError("No numeric feature columns found in the dataset.")
    return cols


def build_windows(X: np.ndarray, window_size: int) -> np.ndarray:
    """Slide a window across X and return flattened windows.

    Returns shape: (n_windows, window_size * n_features)
    """
    n, d = X.shape
    if n < window_size:
        return np.empty((0, window_size * d), dtype=np.float32)
    windows = [X[i: i + window_size].flatten() for i in range(n - window_size + 1)]
    return np.array(windows, dtype=np.float32)


def _train_one(
    model: nn.Module,
    X_windows: np.ndarray,
    epochs: int,
    batch_size: int,
    label: str = "Model",
) -> list:
    """Train one autoencoder. Returns per-epoch loss list."""
    tensor  = torch.FloatTensor(X_windows)
    dataset = TensorDataset(tensor, tensor)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    history   = []

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item()
        avg = total / max(len(loader), 1)
        history.append(round(float(avg), 8))
        print(f"  [{label}] Epoch {epoch:>3}/{epochs}  Loss: {avg:.6f}")
    return history


# ── Main entry ────────────────────────────────────────────────────────────────

def run_training(
    window_size: int,
    epochs: int,
    batch_size: int,
    hidden_ratio: float = 0.5,
    model_choice: str = "both",
) -> dict:
    """Train Model A and Model B, save all artifacts.

    Args:
        window_size  : Timesteps per window  (user input — no default)
        epochs       : Training epochs        (user input — no default)
        batch_size   : Mini-batch size
        hidden_ratio : Controls hidden layer width (fraction of input_dim)
        model_choice : 'A', 'B', or 'both'

    Returns:
        metadata dict (also saved to artifacts/metadata.json)
    """
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(config.DATA_DIR,      exist_ok=True)

    # 1 · Load data
    if not os.path.exists(config.TEP_CSV):
        raise FileNotFoundError(
            f"Dataset not found: {config.TEP_CSV}\n"
            "Run:  python download_data.py"
        )
    df = pd.read_csv(config.TEP_CSV)
    feature_names = find_numeric_columns(df)
    df[feature_names] = df[feature_names].ffill().bfill()
    n_rows = len(df)

    print(f"\n📂  Dataset : {n_rows} rows × {len(feature_names)} features")

    if n_rows < window_size:
        raise RuntimeError(
            f"Dataset has only {n_rows} rows; window_size={window_size} is too large."
        )
    if n_rows < 4320:
        warnings.warn("Dataset < 72 hours — detection quality may be reduced.")

    # 2 · Train / test split
    train_end = max(window_size, int(n_rows * config.TRAIN_FRAC))
    print(f"   Training rows : 0 → {train_end}")
    print(f"   All rows used for detection : 0 → {n_rows}")

    # 3 · Scale
    scaler = MinMaxScaler()
    X_all   = scaler.fit_transform(df[feature_names]).astype(np.float32)
    X_train = X_all[:train_end]

    # 4 · Windows
    Xw_train = build_windows(X_train, window_size)
    if Xw_train.shape[0] == 0:
        raise RuntimeError(
            "Cannot build even one training window. "
            "Use smaller window_size or provide more data."
        )
    input_dim = window_size * len(feature_names)
    print(f"   Input dim : {input_dim}  |  Training windows : {len(Xw_train)}")

    # 5 · Train selected model(s)
    losses_a = []
    losses_b = []

    if model_choice in ("A", "both"):
        print("\n🔵  Training Model A — Deep MLP Autoencoder")
        model_a  = MLPAutoencoder(input_dim, hidden_ratio)
        losses_a = _train_one(model_a, Xw_train, epochs, batch_size, "Model A")
        torch.save(model_a.state_dict(), config.MODEL_A_PATH)

    if model_choice in ("B", "both"):
        print("\n🟠  Training Model B — Shallow MLP Autoencoder")
        model_b  = ShallowMLPAutoencoder(input_dim, hidden_ratio)
        losses_b = _train_one(model_b, Xw_train, epochs, batch_size, "Model B")
        torch.save(model_b.state_dict(), config.MODEL_B_PATH)

    # 7 · Save artifacts
    joblib.dump(scaler, config.SCALER_PATH)

    meta = {
        "window_size"  : window_size,
        "epochs"       : epochs,
        "batch_size"   : batch_size,
        "hidden_ratio" : hidden_ratio,
        "model_choice" : model_choice,
        "feature_names": feature_names,
        "input_dim"    : input_dim,
        "n_rows"       : n_rows,
        "train_end"    : train_end,
        "losses_a"     : losses_a,
        "losses_b"     : losses_b,
    }
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅  Artifacts saved → {config.ARTIFACTS_DIR}")
    return meta
