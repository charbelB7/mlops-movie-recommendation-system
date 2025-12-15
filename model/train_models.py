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
TRAIN_DATA = DEFAULT_DATA_DIR / "train_data.parquet"
TEST_DATA = DEFAULT_DATA_DIR / "test_data.parquet"

M1_DATA = TRAIN_DATA
M2_TRAIN_DATA = TRAIN_DATA
M2_TEST_DATA = TEST_DATA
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
    print("Starting subprocess...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(f"Subprocess completed with return code: {result.returncode}")
    if result.stdout:
        print("STDOUT:")
        print(result.stdout)
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to {description}: exit code {result.returncode}")
    print(f"Successfully completed: {description}")


def ensure_dataset(path: Path) -> Path:
    print(f"DEBUG: Checking dataset path: {path}")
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


def prepare_data() -> None:
    """
    Fetch latest data from S3 and split into Train/Test sets.
    """
    print("\n" + "=" * 68)
    print("PREPARING DATA")
    print("=" * 68)
    
    
    # Define paths
    full_data_path = DEFAULT_DATA_DIR / "clean_data.parquet"
    
    
    # Load data
    print(f"Loading data from {full_data_path}...")
    df = pd.read_parquet(full_data_path)
    print(f"Total records: {len(df)}")
    
    # Split data (80/20)
    print("Splitting data into Train (80%) and Test (20%)...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Save split datasets
    print(f"Saving Train set to {TRAIN_DATA} ({len(train_df)} records)...")
    train_df.to_parquet(TRAIN_DATA, index=False)
    
    print(f"Saving Test set to {TEST_DATA} ({len(test_df)} records)...")
    test_df.to_parquet(TEST_DATA, index=False)
    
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
) -> Tuple[Path, Path]:
    print(f"train_milestone2_dual called with output_path={output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Output directory created: {output_path.parent}")

    train_data = ensure_dataset(M2_TRAIN_DATA)
    user_data = ensure_user_dataset(M2_USER_DATA)
    print(f"Train data: {train_data}")
    print(f"User data: {user_data}")
    print(f"M2_DUAL_TRAIN_SCRIPT: {M2_DUAL_TRAIN_SCRIPT}")
    print(f"M2_DUAL_TRAIN_SCRIPT exists: {M2_DUAL_TRAIN_SCRIPT.exists()}")

    cmd = [
        sys.executable,
        str(M2_DUAL_TRAIN_SCRIPT),
        "--train",
        str(train_data),
        "--all-users",
        str(user_data),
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
    print(f"About to run command: {cmd}")
    run_command(cmd, "train Milestone 2 Dual-Model recommender")
    print("run_command completed, now creating metadata...")
    
    metadata_path = create_metadata(
        artifact_path=output_path,
        data_path=M2_TRAIN_DATA,
        parameters={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "negatives_per_positive": negatives_per_positive
        }
    )
    return output_path,metadata_path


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

    print("\n" + "=" * 68)
    print("TRAINING CONFIGURATION")
    print("=" * 68)
    print(f"skip_m1: {skip_m1}")
    print(f"skip_m2_cf: {skip_m2_cf}")
    print(f"skip_m2_dual: {skip_m2_dual}")
    print(f"Output directory: {out_dir}")
    print("=" * 68)

    # Prepare data (Fetch -> Split)
    prepare_data()

    artifacts: Dict[str, Path] = {}

    if not skip_m1:
        print("\nTraining Milestone 1 model...")
        m1_path = generate_artifact_path("milestone1_cf", out_dir)
        train_milestone1(output_path=m1_path)
        artifacts["milestone1_cf"] = m1_path
    else:
        print("\nSkipping Milestone 1 model (skip_m1=True)")

    if not skip_m2_cf:
        print("\nTraining Milestone 2 CF model...")
        m2_cf_path = generate_artifact_path("milestone2_cf", out_dir)
        train_milestone2_cf(output_path=m2_cf_path)
        artifacts["milestone2_cf"] = m2_cf_path
    else:
        print("\nSkipping Milestone 2 CF model (skip_m2_cf=True)")

    if not skip_m2_dual:
        print("\n" + "=" * 68)
        print("Training Milestone 2 Dual model...")
        print("=" * 68)
        m2_dual_path = generate_artifact_path("milestone2_dual", out_dir)
        print(f"Output path: {m2_dual_path}")
        print(f"Parameters: epochs={ml_epochs}, batch_size={ml_batch_size}, lr={ml_lr}, negatives={ml_negatives}")
        print("Calling train_milestone2_dual...")
        
        try:
            train_milestone2_dual(
                output_path=m2_dual_path,
                epochs=ml_epochs,
                batch_size=ml_batch_size,
                lr=ml_lr,
                negatives_per_positive=ml_negatives,
            )
            print("train_milestone2_dual completed successfully")
            artifacts["milestone2_dual"] = m2_dual_path
        except Exception as e:
            print(f"ERROR in train_milestone2_dual: {e}")
            import traceback
            traceback.print_exc()
            raise
    else:
        print("\nSkipping Milestone 2 Dual model (skip_m2_dual=True)")

    print("\n" + "=" * 68)
    print("TRAINING COMPLETE")
    print("=" * 68)
    print("Artifacts ready:")
    if artifacts:
        for name, path in artifacts.items():
            print(f"  {name}: {path}")
    else:
        print("  No artifacts generated (all models were skipped)")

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
    
    print("\n" + "=" * 68)
    print("COMMAND LINE ARGUMENTS")
    print("=" * 68)
    print(f"train_m1: {args.train_m1}")
    print(f"train_m2_cf: {args.train_m2_cf}")
    print(f"skip_m2_dual: {args.skip_m2_dual}")
    print(f"output_dir: {args.output_dir}")
    print("=" * 68)
    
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
    print("=" * 68)
    print("STARTING TRAIN_MODELS.PY")
    print("=" * 68)
    try:
        main()
        print("\n" + "=" * 68)
        print("TRAIN_MODELS.PY COMPLETED SUCCESSFULLY")
        print("=" * 68)
    except Exception as e:
        print("\n" + "=" * 68)
        print(f"TRAIN_MODELS.PY FAILED WITH ERROR: {e}")
        print("=" * 68)
        import traceback
        traceback.print_exc()
        raise
