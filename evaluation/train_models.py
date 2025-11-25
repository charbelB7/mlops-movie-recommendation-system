"""Utilities for training Milestone 1 and Milestone 2 recommendation models."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, Sequence

ROOT_DIR = Path(__file__).resolve().parents[2]
MILESTONE1_DIR = ROOT_DIR / "milestone1"
MILESTONE2_DIR = ROOT_DIR / "milestone2"
MODEL_DIR = MILESTONE2_DIR / "model"
DEFAULT_OUTPUT_DIR = MILESTONE2_DIR / "evaluation" / "results"

M1_TRAIN_SCRIPT = MILESTONE1_DIR / "model" / "train_item_cf.py"
M2_CF_TRAIN_SCRIPT = MODEL_DIR / "train_item_cf.py"
M2_ML_TRAIN_SCRIPT = MODEL_DIR / "train_item_cf_ml.py"

M1_DATA = MILESTONE1_DIR / "model" / "data" / "clean_data.parquet"
M2_TRAIN_DATA = MODEL_DIR / "data" / "Train" / "clean_data.parquet"
M2_USER_DATA = MODEL_DIR / "data" / "user_data.csv"

DEFAULT_K = 100
DEFAULT_ALPHA = 0.7
DEFAULT_ML_EPOCHS = 20
DEFAULT_ML_BATCH_SIZE = 4096
DEFAULT_ML_LR = 3e-4
DEFAULT_ML_NEGATIVES = 4

ARTIFACT_FILENAMES = {
    "milestone1_cf": "milestone1_cf.pkl.gz",
    "milestone2_cf": "milestone2_cf.pkl.gz",
    "milestone2_ml": "milestone2_ml.pkl.gz",
}


def artifact_path(name: str, output_dir: Path | None = None) -> Path:
    try:
        filename = ARTIFACT_FILENAMES[name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"Unknown artifact name: {name}") from exc
    base_dir = output_dir or DEFAULT_OUTPUT_DIR
    return base_dir / filename


def run_command(cmd: Sequence[str], description: str) -> None:
    print(f"\n{'=' * 68}\n{description}\n{'=' * 68}")
    print("Command:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr)
        raise RuntimeError(f"Failed to {description}: exit code {result.returncode}")


def ensure_dataset(path: Path) -> Path:
    if path.exists():
        return path
    alt = path.with_suffix(".csv")
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Dataset not found: {path}")


def ensure_user_dataset(path: Path) -> Path:
    if path.exists():
        return path
    alt = path.with_suffix(".parquet")
    if alt.exists():
        return alt
    raise FileNotFoundError(
        "Missing user attribute dataset required for training: " f"{path}"
    )


def train_milestone1(
    *,
    force: bool,
    output_path: Path,
    k: int = DEFAULT_K,
    alpha: float = DEFAULT_ALPHA,
) -> Path:
    if output_path.exists() and not force:
        print(
            f"Skipping Milestone 1 training; artifact already exists at {output_path}"
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(M1_TRAIN_SCRIPT),
        "--clean",
        str(ensure_dataset(M1_DATA)),
        "--out",
        str(output_path),
        "--k",
        str(k),
        "--alpha",
        str(alpha),
    ]
    run_command(cmd, "train Milestone 1 collaborative filtering model")
    return output_path


def train_milestone2_cf(
    *,
    force: bool,
    output_path: Path,
    k: int = DEFAULT_K,
    alpha: float = DEFAULT_ALPHA,
) -> Path:
    if output_path.exists() and not force:
        print(
            f"Skipping Milestone 2 CF training; artifact already exists at {output_path}"
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(M2_CF_TRAIN_SCRIPT),
        "--clean",
        str(ensure_dataset(M2_TRAIN_DATA)),
        "--all-users",
        str(ensure_user_dataset(M2_USER_DATA)),
        "--out",
        str(output_path),
        "--k",
        str(k),
        "--alpha",
        str(alpha),
    ]
    run_command(cmd, "train Milestone 2 hybrid CF model")
    return output_path


def train_milestone2_ml(
    *,
    force: bool,
    output_path: Path,
    epochs: int = DEFAULT_ML_EPOCHS,
    batch_size: int = DEFAULT_ML_BATCH_SIZE,
    lr: float = DEFAULT_ML_LR,
    negatives_per_positive: int = DEFAULT_ML_NEGATIVES,
) -> Path:
    if output_path.exists() and not force:
        print(
            f"Skipping Milestone 2 ML training; artifact already exists at {output_path}"
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(M2_ML_TRAIN_SCRIPT),
        "--train",
        str(ensure_dataset(M2_TRAIN_DATA)),
        "--all-users",
        str(ensure_user_dataset(M2_USER_DATA)),
        "--out",
        str(output_path),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
        "--negatives-per-positive",
        str(max(0, negatives_per_positive)),
    ]
    run_command(cmd, "train Milestone 2 ML recommender")
    return output_path


def train_all(
    *,
    force: bool = False,
    output_dir: Path | None = None,
    skip_m1: bool = False,
    skip_m2_cf: bool = False,
    skip_m2_ml: bool = False,
    ml_epochs: int = DEFAULT_ML_EPOCHS,
    ml_batch_size: int = DEFAULT_ML_BATCH_SIZE,
    ml_lr: float = DEFAULT_ML_LR,
    ml_negatives: int = DEFAULT_ML_NEGATIVES,
) -> Dict[str, Path]:
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts: Dict[str, Path] = {}

    m1_path = artifact_path("milestone1_cf", out_dir)
    if skip_m1:
        if not m1_path.exists():
            raise FileNotFoundError(
                f"Milestone 1 artifact missing at {m1_path}. Remove --skip-m1 or run training first."
            )
        print(
            f"Skipping Milestone 1 training (requested). Using existing artifact {m1_path}."
        )
    else:
        train_milestone1(force=force, output_path=m1_path)
    artifacts["milestone1_cf"] = m1_path

    m2_cf_path = artifact_path("milestone2_cf", out_dir)
    if skip_m2_cf:
        if not m2_cf_path.exists():
            raise FileNotFoundError(
                f"Milestone 2 CF artifact missing at {m2_cf_path}. Remove --skip-m2-cf or run training first."
            )
        print(
            f"Skipping Milestone 2 CF training (requested). Using existing artifact {m2_cf_path}."
        )
    else:
        train_milestone2_cf(force=force, output_path=m2_cf_path)
    artifacts["milestone2_cf"] = m2_cf_path

    m2_ml_path = artifact_path("milestone2_ml", out_dir)
    if skip_m2_ml:
        if not m2_ml_path.exists():
            raise FileNotFoundError(
                f"Milestone 2 ML artifact missing at {m2_ml_path}. Remove --skip-m2-ml or run training first."
            )
        print(
            f"Skipping Milestone 2 ML training (requested). Using existing artifact {m2_ml_path}."
        )
    else:
        train_milestone2_ml(
            force=force,
            output_path=m2_ml_path,
            epochs=ml_epochs,
            batch_size=ml_batch_size,
            lr=ml_lr,
            negatives_per_positive=ml_negatives,
        )
    artifacts["milestone2_ml"] = m2_ml_path

    print("\nArtifacts ready:")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")

    return artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Milestone 1 and Milestone 2 models"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain models even if artifacts already exist",
    )
    parser.add_argument(
        "--skip-m1",
        action="store_true",
        help="Skip Milestone 1 training (requires existing artifact)",
    )
    parser.add_argument(
        "--skip-m2-cf",
        action="store_true",
        help="Skip Milestone 2 CF training (requires existing artifact)",
    )
    parser.add_argument(
        "--skip-m2-ml",
        action="store_true",
        help="Skip Milestone 2 ML training (requires existing artifact)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to store trained artifacts",
    )
    parser.add_argument(
        "--ml-epochs",
        type=int,
        default=DEFAULT_ML_EPOCHS,
        help="Epochs for ML training",
    )
    parser.add_argument(
        "--ml-batch-size",
        type=int,
        default=DEFAULT_ML_BATCH_SIZE,
        help="Batch size for ML training",
    )
    parser.add_argument(
        "--ml-lr",
        type=float,
        default=DEFAULT_ML_LR,
        help="Learning rate for ML training",
    )
    parser.add_argument(
        "--ml-negatives",
        type=int,
        default=DEFAULT_ML_NEGATIVES,
        help="Number of sampled negatives per positive interaction for ML training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_all(
        force=args.force,
        output_dir=args.output_dir,
        skip_m1=args.skip_m1,
        skip_m2_cf=args.skip_m2_cf,
        skip_m2_ml=args.skip_m2_ml,
        ml_epochs=args.ml_epochs,
        ml_batch_size=args.ml_batch_size,
        ml_lr=args.ml_lr,
        ml_negatives=args.ml_negatives,
    )


if __name__ == "__main__":
    main()
