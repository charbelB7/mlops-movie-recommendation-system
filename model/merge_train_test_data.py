#!/usr/bin/env python3
"""
Merge Train and Test Data Script
--------------------------------
This script merges clean_data.csv from Train and Test directories
and saves the combined dataset to the data directory root.

Train data is placed first (as it's older), followed by Test data.
"""

import pandas as pd
import os
import argparse
from pathlib import Path


def merge_train_test_data(data_dir: str = None, output_filename: str = "clean_data"):
    """
    Merge Train and Test clean_data files into a single dataset.
    
    Args:
        data_dir: Path to data directory (default: script location)
        output_filename: Base name for output files (default: "clean_data")
    """
    # Get script directory to find data directory
    if data_dir is None:
        script_dir = Path(__file__).parent
        data_dir = script_dir / "data"
    else:
        data_dir = Path(data_dir)
    
    train_path = data_dir / "Train" / "clean_data.csv"
    test_path = data_dir / "Test" / "clean_data.csv"
    
    # Check if files exist
    if not train_path.exists():
        print(f"Error: Train data file not found: {train_path}")
        return 1
    
    if not test_path.exists():
        print(f"Error: Test data file not found: {test_path}")
        return 1
    
    print(f"Loading Train data from: {train_path}")
    train_data = pd.read_csv(train_path)
    print(f"  - Loaded {len(train_data)} rows from Train")
    
    print(f"Loading Test data from: {test_path}")
    test_data = pd.read_csv(test_path)
    print(f"  - Loaded {len(test_data)} rows from Test")
    
    # Merge: Train first (older), then Test (newer)
    print("\nMerging datasets (Train first, then Test)...")
    combined_data = pd.concat([train_data, test_data], ignore_index=True)
    
    print(f"Combined dataset: {len(combined_data)} rows")
    print(f"  - Train: {len(train_data)} rows")
    print(f"  - Test: {len(test_data)} rows")
    
    # Save to data directory root
    output_dir = data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = output_dir / f"{output_filename}.parquet"
    csv_path = output_dir / f"{output_filename}.csv"
    
    print(f"\nSaving merged dataset to:")
    print(f"  - {parquet_path}")
    print(f"  - {csv_path}")
    
    # Save as both parquet and CSV
    combined_data.to_parquet(parquet_path, index=False)
    combined_data.to_csv(csv_path, index=False)
    
    print(f"\nMerge complete! Combined dataset saved with {len(combined_data)} rows.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description='Merge Train and Test clean_data files into a single dataset'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Path to data directory (default: script location/data)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='clean_data',
        help='Base name for output files (default: clean_data)'
    )
    
    args = parser.parse_args()
    
    return merge_train_test_data(args.data_dir, args.output)


if __name__ == "__main__":
    exit(main())

