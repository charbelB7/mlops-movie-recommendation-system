import pandas as pd
import sys

try:
    df = pd.read_parquet("model/.data/Train/clean_data.parquet")
    print("Columns:", df.columns.tolist())
    print("Head:", df.head())
except Exception as e:
    print(e)
