"""
realtime_sim.py — Row-by-row streaming simulator for dashboard SSE.

Used by Flask route /api/simulate to push sensor readings live.
"""

import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def stream_rows(delay: float = 0.5):
    """Generator: yields one scored row at a time as a JSON string.

    Args:
        delay : Seconds to pause between rows (default 0.5 s)
    """
    if not os.path.exists(config.OUTPUT_CSV):
        yield json.dumps({"error": "Output CSV not found. Run the pipeline first."})
        return

    df = pd.read_csv(config.OUTPUT_CSV).fillna(0)

    for _, row in df.iterrows():
        payload = {
            "score_a"    : float(row.get("anomaly_score_model_a", 0)),
            "score_b"    : float(row.get("anomaly_score_model_b", 0)),
            "top_feature": str(row.get("top_feature_1", "")),
        }
        yield json.dumps(payload)
        time.sleep(delay)
