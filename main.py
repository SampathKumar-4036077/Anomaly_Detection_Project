"""
main.py — CLI entry point for the Anomaly Detection Pipeline.

Usage (window and epochs are REQUIRED — entered on presentation day):
    python main.py --window 60 --epochs 30 --model A
    python main.py --window 60 --epochs 30 --model both
"""

import argparse
import sys

from pipeline.train import run_training
from pipeline.detect import run_detection


def parse_args():
    parser = argparse.ArgumentParser(
        description="MLP Autoencoder — Industrial Sensor Anomaly Detection"
    )
    # ── Required inputs (no defaults — entered on presentation day) ──
    parser.add_argument("--window",   type=int, required=True,
                        help="Sliding window size (e.g. 60)")
    parser.add_argument("--epochs",   type=int, required=True,
                        help="Training epochs (e.g. 20)")
    # ── Model selection ─────────────────────────────────────────────
    parser.add_argument("--model", type=str, default="both",
                        choices=["A", "B", "both"],
                        help="Which model to train: A (Deep), B (Shallow), or both")
    # ── Optional ────────────────────────────────────────────────────
    parser.add_argument("--batch_size",    type=int,   default=64)
    parser.add_argument("--hidden_ratio",  type=float, default=0.5,
                        help="Hidden layer width as fraction of input_dim")

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("   ANOMALY DETECTION SYSTEM  — MLP Autoencoder")
    print("   Dataset : TEP (Tennessee Eastman Process)")
    print(f"   Window  : {args.window}   |   Epochs: {args.epochs}")
    print(f"   Model   : {args.model}")
    print("=" * 55)

    # Step 1 — Train
    model_label = {"A": "Model A (Deep)", "B": "Model B (Shallow)", "both": "both models"}[args.model]
    print(f"\n📚  Step 1 / 2 : Training {model_label} …")
    run_training(
        window_size  = args.window,
        epochs       = args.epochs,
        batch_size   = args.batch_size,
        hidden_ratio = args.hidden_ratio,
        model_choice = args.model,
    )

    # Step 2 — Detect
    print("\n🔍  Step 2 / 2 : Running anomaly detection …")
    df_out = run_detection(model_choice=args.model)

    print("\n" + "=" * 55)
    print("   ✅  Pipeline complete!")
    print("   Start dashboard : python dashboard/app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
