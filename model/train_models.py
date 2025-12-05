"""Utilities for training Milestone 1 and Milestone 2 recommendation models."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Sequence, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from s3_utils import S3Utils
from metadata_manager import create_metadata

PARENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PARENT_DIR / '.data'
DEFAULT_OUTPUT_DIR = PARENT_DIR / ".artifacts"

# Assuming M1 script is also in model/ or we just use the same one
M1_TRAIN_SCRIPT = PARENT_DIR / "train_item_cf.py"
M2_CF_TRAIN_SCRIPT = PARENT_DIR / "train_item_cf.py"
M2_ML_TRAIN_SCRIPT = PARENT_DIR / "train_item_cf_ml.py"
M2_DUAL_TRAIN_SCRIPT = PARENT_DIR / "train_dual_model.py"

# Data paths
# Original code had MILESTONE1_DIR / "model" / "data" / "clean_data.parquet"
# In team-7/model/.data, let's see what we have.
# list_dir output for model/data was not fully shown but numChildren=14.
# We'll assume standard locations.
M1_DATA = DEFAULT_DATA_DIR / "clean_data.parquet"
M2_TRAIN_DATA = DEFAULT_DATA_DIR / "Train" / "clean_data.parquet"
M2_TEST_DATA = DEFAULT_DATA_DIR / "Test" / "clean_data.parquet"
M2_USER_DATA = DEFAULT_DATA_DIR / "user_data.csv"

DEFAULT_K = 100
DEFAULT_ALPHA = 0.7
DEFAULT_ML_EPOCHS = 20
DEFAULT_ML_BATCH_SIZE = 4096
DEFAULT_ML_LR = 3e-4
DEFAULT_ML_NEGATIVES = 4


def generate_artifact_path(name: str, output_dir: Path | None = None) -> Path:
    base_dir = output_dir or DEFAULT_OUTPUT_DIR
    timestamp = datetime.now().strftime("%Y-%m-%dT-%H-%M-%S")
    filename = f"{name}_{timestamp}.pkl.gz"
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
    print(f"DEBUG: Checking dataset path: {path}")
    if path.exists():
        return path
    alt = path.with_suffix(".csv")
    if alt.exists():
        return alt
    # Fallback to checking if it exists in model/.data directly if Train/ is missing
    if "Train" in str(path):
        fallback = path.parent.parent / path.name
        if fallback.exists():
            return fallback
        fallback_csv = fallback.with_suffix(".csv")
        if fallback_csv.exists():
            return fallback_csv
            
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


def prepare_data() -> None:
    """
    Fetch latest data from S3 and split into Train/Test sets.
    """
    print("\n" + "=" * 68)
    print("PREPARING DATA")
    print("=" * 68)
    
    # Initialize S3 Utils
    s3 = S3Utils()
    
    # Define paths
    full_data_path = DEFAULT_DATA_DIR / "clean_data.parquet"
    train_dir = DEFAULT_DATA_DIR / "Train"
    test_dir = DEFAULT_DATA_DIR / "Test"
    
    # Ensure directories exist
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Download full dataset
    print(f"Fetching latest dataset from S3...")
    success = s3.download_file("data/clean_data.parquet", str(full_data_path))
    
    if not success:
        print("Failed to download data from S3. Checking if local data exists...")
        if not full_data_path.exists():
            raise RuntimeError("No data available (S3 download failed and no local file).")
        print("Using existing local data.")
    
    # Load data
    print(f"Loading data from {full_data_path}...")
    df = pd.read_parquet(full_data_path)
    print(f"Total records: {len(df)}")
    
    # Split data (80/20)
    print("Splitting data into Train (80%) and Test (20%)...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Save split datasets
    train_path = train_dir / "clean_data.parquet"
    test_path = test_dir / "clean_data.parquet"
    
    print(f"Saving Train set to {train_path} ({len(train_df)} records)...")
    train_df.to_parquet(train_path, index=False)
    
    print(f"Saving Test set to {test_path} ({len(test_df)} records)...")
    test_df.to_parquet(test_path, index=False)
    
    print("Data preparation complete.")


def train_milestone1(
    *,
    output_path: Path,
    k: int = DEFAULT_K,
    alpha: float = DEFAULT_ALPHA,
) -> Path:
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
    
    create_metadata(
        artifact_path=output_path,
        data_path=M1_DATA,
        parameters={"k": k, "alpha": alpha}
    )
    return output_path


def train_milestone2_cf(
    *,
    output_path: Path,
    k: int = DEFAULT_K,
    alpha: float = DEFAULT_ALPHA,
) -> Path:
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
    
    create_metadata(
        artifact_path=output_path,
        data_path=M2_TRAIN_DATA,
        parameters={"k": k, "alpha": alpha}
    )
    return output_path


def train_milestone2_dual(
    *,
    output_path: Path,
    epochs: int = DEFAULT_ML_EPOCHS,
    batch_size: int = DEFAULT_ML_BATCH_SIZE,
    lr: float = DEFAULT_ML_LR,
    negatives_per_positive: int = DEFAULT_ML_NEGATIVES,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(M2_DUAL_TRAIN_SCRIPT),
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
    run_command(cmd, "train Milestone 2 Dual-Model recommender")
    
    create_metadata(
        artifact_path=output_path,
        data_path=M2_TRAIN_DATA,
        parameters={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "negatives_per_positive": negatives_per_positive
        }
    )
    return output_path


def train_all(
    *,
    output_dir: Path | None = None,
    skip_m1: bool = False,
    skip_m2_cf: bool = False,
    skip_m2_dual: bool = False,
    ml_epochs: int = DEFAULT_ML_EPOCHS,
    ml_batch_size: int = DEFAULT_ML_BATCH_SIZE,
    ml_lr: float = DEFAULT_ML_LR,
    ml_negatives: int = DEFAULT_ML_NEGATIVES,
) -> Dict[str, Path]:
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data (Fetch -> Split)
    prepare_data()

    artifacts: Dict[str, Path] = {}

    if not skip_m1:
        m1_path = generate_artifact_path("milestone1_cf", out_dir)
        train_milestone1(output_path=m1_path)
        artifacts["milestone1_cf"] = m1_path

    if not skip_m2_cf:
        m2_cf_path = generate_artifact_path("milestone2_cf", out_dir)
        train_milestone2_cf(output_path=m2_cf_path)
        artifacts["milestone2_cf"] = m2_cf_path

    if not skip_m2_dual:
        m2_dual_path = generate_artifact_path("milestone2_dual", out_dir)
        train_milestone2_dual(
            output_path=m2_dual_path,
            epochs=ml_epochs,
            batch_size=ml_batch_size,
            lr=ml_lr,
            negatives_per_positive=ml_negatives,
        )
        artifacts["milestone2_dual"] = m2_dual_path

    print("\nArtifacts ready:")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")

    return artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Milestone 1 and Milestone 2 models"
    )
    parser.add_argument(
        "--train-m1",
        action="store_true",
        help="Train Milestone 1 model (default: False)",
    )
    parser.add_argument(
        "--train-m2-cf",
        action="store_true",
        help="Train Milestone 2 CF model (default: False)",
    )
    parser.add_argument(
        "--skip-m2-dual",
        action="store_true",
        help="Skip Milestone 2 Dual-Model training",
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
        output_dir=args.output_dir,
        skip_m1=not args.train_m1,
        skip_m2_cf=not args.train_m2_cf,
        skip_m2_dual=args.skip_m2_dual,
        ml_epochs=args.ml_epochs,
        ml_batch_size=args.ml_batch_size,
        ml_lr=args.ml_lr,
        ml_negatives=args.ml_negatives,
    )


if __name__ == "__main__":
    main()
