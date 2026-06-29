"""
dashboard/app.py — Flask web server for the Anomaly Detection Dashboard.

Routes:
  GET  /                → index.html
  POST /api/run         → start training + detection in background thread
  GET  /api/status      → pipeline progress
  GET  /api/results     → scored CSV as JSON (last 500 rows)
  GET  /api/shap?index= → SHAP feature importance
  GET  /api/compare     → Model A vs B scores (last 200 rows)
  GET  /api/simulate    → Server-Sent Events real-time stream

Start: python dashboard/app.py
"""

import json
import os
import sys
import threading

import pandas as pd
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.train import run_training
from pipeline.detect import run_detection
from simulation.realtime_sim import stream_rows
import config

app = Flask(__name__)

# ── Global pipeline state ─────────────────────────────────────────────────────
_state = {
    "running": False,
    "step"   : "Idle",
    "done"   : False,
    "error"  : "",
}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify(_state)


@app.route("/api/run", methods=["POST"])
def run_pipeline():
    global _state
    if _state["running"]:
        return jsonify({"error": "Pipeline is already running. Please wait."}), 400

    data = request.get_json(force=True)
    window       = int(data.get("window",       0))
    epochs       = int(data.get("epochs",       0))
    batch_size   = int(data.get("batch_size",  64))
    model_choice = str(data.get("model",       "both")).strip()

    if model_choice not in ("A", "B", "both"):
        model_choice = "both"

    if window <= 0 or epochs <= 0:
        return jsonify({"error": "Window size and epochs must be positive integers."}), 400

    def _run():
        global _state
        _state = {"running": True, "step": "Training models…", "done": False, "error": ""}
        try:
            run_training(window, epochs, batch_size, model_choice=model_choice)
            _state["step"] = "Detecting anomalies…"
            run_detection(model_choice=model_choice)
            _state = {"running": False, "step": "Done", "done": True, "error": ""}
        except Exception as exc:
            _state = {"running": False, "step": "", "done": False, "error": str(exc)}

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return jsonify({"message": "Pipeline started successfully."})


@app.route("/api/results")
def results():
    if not os.path.exists(config.OUTPUT_CSV):
        return jsonify({"error": "No results yet. Run the pipeline first."}), 404

    df   = pd.read_csv(config.OUTPUT_CSV)
    tail = df.tail(500).fillna(0)

    latest_a   = tail["anomaly_score_model_a"].dropna()
    latest_val = float(latest_a.iloc[-1]) if not latest_a.empty else 0.0
    top_feat   = str(tail["top_feature_1"].iloc[-1]) if "top_feature_1" in tail else ""

    return jsonify({
        "indices"      : list(range(len(tail))),
        "scores_a"     : tail["anomaly_score_model_a"].round(2).tolist(),
        "scores_b"     : tail["anomaly_score_model_b"].round(2).tolist(),
        "latest_score" : round(latest_val, 2),
        "top_feature"  : top_feat,
        "total_rows"   : int(len(df)),
    })


@app.route("/api/shap")
def shap_route():
    try:
        from pipeline.shap_explain import get_shap_values
        index = int(request.args.get("index", 100))
        data  = get_shap_values(index)
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/compare")
def compare():
    if not os.path.exists(config.OUTPUT_CSV):
        return jsonify({"error": "No results yet. Run the pipeline first."}), 404

    df   = pd.read_csv(config.OUTPUT_CSV).tail(200).fillna(0)
    return jsonify({
        "indices": list(range(len(df))),
        "model_a": df["anomaly_score_model_a"].round(2).tolist(),
        "model_b": df["anomaly_score_model_b"].round(2).tolist(),
    })


@app.route("/api/simulate")
def simulate():
    """Server-Sent Events stream: one scored row every 0.5 s."""
    def generate():
        for payload_str in stream_rows(delay=0.5):
            yield f"data: {payload_str}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀  Dashboard → http://localhost:5000")
    app.run(debug=True, port=5000, threaded=True, use_reloader=False)
