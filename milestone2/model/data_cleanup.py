#!/usr/bin/env python3
"""
Data Cleanup Script
-------------------
This script cleans the merged datasets containing user, movie and event data
and treats it to make it ready for training.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def ensure_list(val):
    """Convert value to list format."""
    if isinstance(val, list):
        return val
    elif isinstance(val, np.ndarray):
        return val.tolist()
    elif pd.isna(val):
        return []
    else:
        return [val]


def clean_data(input_path, output_dir):
    """
    Clean and process the merged data.
    
    Args:
        input_path: Path to input parquet file
        output_dir: Directory to save cleaned data
    """
    print(f"Reading data from {input_path}...")
    pd.set_option('display.max_columns', None)
    raw_df = pd.read_parquet(input_path)
    
    print(f"Initial shape: {raw_df.shape}")
    print("\nInitial info:")
    print(raw_df.info())
    print("\nMissing values:")
    print(raw_df.isnull().sum())
    
    # Fix status - fill missing with 'Released'
    raw_df.loc[raw_df['status'].isna(), 'status'] = 'Released'
    
    # Drop unnecessary and empty columns (columns with >8000 missing values)
    columns_to_drop = raw_df.columns[raw_df.isnull().sum() > 8000]
    print(f"\nDropping columns with >8000 missing values: {columns_to_drop.tolist()}")
    raw_df.drop(columns=columns_to_drop, inplace=True)
    
    # Drop redundant columns
    redundant_cols = ['imdb_id', 'production_countries_name', 'genres_name', 
                      'production_companies_name', 'spoken_languages_name']
    existing_redundant = [col for col in redundant_cols if col in raw_df.columns]
    if existing_redundant:
        print(f"Dropping redundant columns: {existing_redundant}")
        raw_df.drop(columns=existing_redundant, inplace=True)
    
    # Replace 'null' strings with actual NaN values
    raw_df['release_date'] = raw_df['release_date'].replace('null', np.nan)
    
    # Convert to datetime
    raw_df['release_date'] = pd.to_datetime(raw_df['release_date'], errors='coerce')
    raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'], errors='coerce')
    
    # Fill missing genres_id with mode
    if 'genres_id' in raw_df.columns:
        genres_id = raw_df['genres_id'].explode().dropna()
        if len(genres_id) > 0:
            genre_cnt = genres_id.value_counts()
            genre_mode = genre_cnt.idxmax()
            print(f"\nFilling missing genres_id with mode: {genre_mode}")
            raw_df['genres_id'] = raw_df['genres_id'].fillna(genre_mode)
    
    # Fill missing production_companies_id with mode
    if 'production_companies_id' in raw_df.columns:
        prod_id = raw_df['production_companies_id'].explode().dropna()
        if len(prod_id) > 0:
            prod_cnt = prod_id.value_counts()
            prod_mode = prod_cnt.idxmax()
            print(f"Filling missing production_companies_id with mode: {prod_mode}")
            raw_df['production_companies_id'] = raw_df['production_companies_id'].fillna(prod_mode)
    
    # Fill missing production_countries_iso_3166_1 with mode
    if 'production_countries_iso_3166_1' in raw_df.columns:
        prod_id = raw_df['production_countries_iso_3166_1'].explode().dropna()
        if len(prod_id) > 0:
            prod_cnt = prod_id.value_counts()
            prod_mode = prod_cnt.idxmax()
            print(f"Filling missing production_countries_iso_3166_1 with mode: {prod_mode}")
            raw_df['production_countries_iso_3166_1'] = raw_df['production_countries_iso_3166_1'].fillna(prod_mode)
    
    # Fill missing spoken_languages_iso_639_1 with mode
    if 'spoken_languages_iso_639_1' in raw_df.columns:
        lang_id = raw_df['spoken_languages_iso_639_1'].explode().dropna()
        if len(lang_id) > 0:
            lang_cnt = lang_id.value_counts()
            lang_mode = lang_cnt.idxmax()
            print(f"Filling missing spoken_languages_iso_639_1 with mode: {lang_mode}")
            raw_df['spoken_languages_iso_639_1'] = raw_df['spoken_languages_iso_639_1'].fillna(lang_mode)
    
    # Fill empty strings for overview and poster_path
    if 'overview' in raw_df.columns:
        raw_df['overview'] = raw_df['overview'].fillna('')
    if 'poster_path' in raw_df.columns:
        raw_df['poster_path'] = raw_df['poster_path'].fillna('')
    
    # Fix data types - convert numeric columns
    int_columns = ['vote_average', 'vote_count', 'popularity', 'revenue', 'budget', 'rating']
    for col in int_columns:
        if col in raw_df.columns:
            print(f"Converting {col} to numeric...")
            raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')
    
    # Convert adult to boolean
    if 'adult' in raw_df.columns:
        raw_df['adult'] = raw_df['adult'].astype(bool)
    
    # Ensure list columns are properly formatted
    list_columns = ['genres_id', 'spoken_languages_iso_639_1', 
                    'production_countries_iso_3166_1', 'production_companies_id']
    for col in list_columns:
        if col in raw_df.columns:
            raw_df[col] = raw_df[col].apply(ensure_list)
    
    # Add profit column
    if 'revenue' in raw_df.columns and 'budget' in raw_df.columns:
        print("\nAdding profit column...")
        raw_df['profit'] = raw_df['revenue'] - raw_df['budget']
    
    # One-hot encode categorical features
    categorical_features = ['gender', 'occupation', 'original_language', 'status']
    existing_categorical = [col for col in categorical_features if col in raw_df.columns]
    if existing_categorical:
        print(f"\nOne-hot encoding categorical features: {existing_categorical}")
        raw_df = pd.get_dummies(raw_df, columns=existing_categorical, prefix=existing_categorical)
    
    print("\nFinal info:")
    print(raw_df.info())
    print(f"\nFinal shape: {raw_df.shape}")
    print(f"\nRemaining missing values:")
    print(raw_df.isnull().sum().sum())
    
    # Save cleaned data
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = output_dir / "clean_data.parquet"
    csv_path = output_dir / "clean_data.csv"
    
    print(f"\nSaving cleaned data to:")
    print(f"  - {parquet_path}")
    print(f"  - {csv_path}")
    
    raw_df.to_parquet(parquet_path, index=False)
    raw_df.to_csv(csv_path, index=False)
    
    print("\nData cleanup complete!")
    return raw_df


def main():
    # Get script directory to make paths relative to script location
    script_dir = Path(__file__).parent
    default_input = script_dir / "data" / "Test" / "merged_data_test_2025-10-18.parquet"
    default_output = script_dir / "data" / "Test"
    
    parser = argparse.ArgumentParser(
        description='Clean and process merged movie/user/event data'
    )
    parser.add_argument(
        '--input',
        type=str,
        default=str(default_input),
        help=f'Path to input parquet file (default: {default_input})'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(default_output),
        help=f'Directory to save cleaned data files (default: {default_output})'
    )
    
    args = parser.parse_args()
    
    # Convert to absolute paths
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        print("\nPlease provide a valid input file using --input")
        return 1
    
    clean_data(str(input_path), str(output_dir))
    return 0


if __name__ == "__main__":
    main()

