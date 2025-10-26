#!/bin/bash
# Data Cleanup Script for Unix/Linux/Mac
# Cleans merged data and prepares it for training

echo "Running data cleanup..."

# Change to script directory to ensure relative paths work
cd "$(dirname "$0")"

# If no arguments provided, script will use its built-in defaults
# (data/Test/merged_data_test_2025-10-18.parquet -> data/Test/)
if [ -z "$1" ]; then
    echo "Using script defaults: data/Test/merged_data_test_2025-10-18.parquet"
    python3 data_cleanup.py
elif [ -z "$2" ]; then
    echo "Using custom input: $1"
    python3 data_cleanup.py --input "$1"
else
    echo "Using custom input: $1 and output: $2"
    python3 data_cleanup.py --input "$1" --output-dir "$2"
fi

if [ $? -eq 0 ]; then
    echo ""
    echo "Data cleanup completed successfully!"
else
    echo ""
    echo "Data cleanup failed!"
    exit 1
fi

