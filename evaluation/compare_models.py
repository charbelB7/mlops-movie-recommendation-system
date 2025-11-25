"""Compare Milestone 1, Milestone 2 CF, and Milestone 2 ML recommendation models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from run_model_pipeline import (
    K_VALUES,
    RESULTS_FILENAME,
    run_pipeline,
)
from train_models import (
    DEFAULT_ML_BATCH_SIZE,
    DEFAULT_ML_EPOCHS,
    DEFAULT_ML_LR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_ML_NEGATIVES,
)

MODEL_ORDER = ["milestone1_cf", "milestone2_cf", "milestone2_ml"]
MODEL_LABELS = {
    "milestone1_cf": "Milestone 1 CF",
    "milestone2_cf": "Milestone 2 CF",
    "milestone2_ml": "Milestone 2 ML",
}


def format_metrics(segment_name: str, segment_data: Dict[str, Any]) -> None:
    models = segment_data.get("models", {})
    if not models:
        print(f"\nSegment {segment_name}: no evaluation data available")
        return

    print(f"\nSegment: {segment_name} (users={segment_data.get('num_users', 0)})")
    header = f"{'Metric':<15}{'Milestone 1 CF':>16}{'Milestone 2 CF':>16}{'Milestone 2 ML':>16}{'Δ(ML-CF)':>12}"
    print(header)
    print("-" * len(header))

    def get_metric(model_key: str, k: int, metric: str) -> float:
        model_metrics = models.get(model_key, {}).get("metrics", {})
        return float(model_metrics.get(f"@{k}", {}).get(metric, 0.0))

    for k in K_VALUES:
        for metric in ("precision", "recall", "ndcg"):
            m1 = get_metric("milestone1_cf", k, metric)
            m2_cf = get_metric("milestone2_cf", k, metric)
            m2_ml = get_metric("milestone2_ml", k, metric)
            delta = m2_ml - m2_cf
            label = f"{metric.capitalize()}@{k}"
            print(f"{label:<15}{m1:>16.4f}{m2_cf:>16.4f}{m2_ml:>16.4f}{delta:>12.4f}")


def format_improvements(improvements: Dict[str, Any]) -> None:
    if not improvements:
        return
    print("\nImprovements vs Milestone 2 CF (absolute deltas)")
    for segment, segment_improvements in improvements.items():
        print(f"  Segment: {segment}")
        for k in K_VALUES:
            key = f"@{k}"
            diff = segment_improvements.get(key, {})
            prec = diff.get("precision", 0.0)
            rec = diff.get("recall", 0.0)
            ndcg = diff.get("ndcg", 0.0)
            print(f"    {key:<6} ΔP={prec:+.4f}, ΔR={rec:+.4f}, ΔNDCG={ndcg:+.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train (optional) and compare Milestone recommendation models"
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Retrain models even if artifacts exist",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing artifacts without retraining",
    )
    parser.add_argument(
        "--no-segments",
        action="store_true",
        help="Evaluate all test users as a single cohort only (default: segment by cold/warm/mixed)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where artifacts and evaluation outputs reside",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress pipeline verbosity",
    )
    parser.add_argument(
        "--ml-epochs",
        type=int,
        default=DEFAULT_ML_EPOCHS,
        help="Epochs for ML training when retraining",
    )
    parser.add_argument(
        "--ml-batch-size",
        type=int,
        default=DEFAULT_ML_BATCH_SIZE,
        help="Batch size for ML training when retraining",
    )
    parser.add_argument(
        "--ml-lr",
        type=float,
        default=DEFAULT_ML_LR,
        help="Learning rate for ML training when retraining",
    )
    parser.add_argument(
        "--ml-negatives",
        type=int,
        default=DEFAULT_ML_NEGATIVES,
        help="Sampled negatives per positive interaction for ML training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = run_pipeline(
        force_train=args.force_train,
        skip_train=args.skip_train,
        evaluate_segments_flag=not args.no_segments,
        output_dir=args.output_dir,
        verbose=not args.quiet,
        ml_epochs=args.ml_epochs,
        ml_batch_size=args.ml_batch_size,
        ml_lr=args.ml_lr,
        ml_negatives=args.ml_negatives,
    )

    segments = results.get("segments", {})
    if not segments:
        print("No evaluation results available.")
        return

    for segment_name, segment_data in segments.items():
        format_metrics(segment_name, segment_data)

    improvements = results.get("improvements_vs_cf", {})
    format_improvements(improvements)

    results_path = args.output_dir / RESULTS_FILENAME
    print(f"\nFull comparison JSON: {results_path}")


if __name__ == "__main__":
    main()
