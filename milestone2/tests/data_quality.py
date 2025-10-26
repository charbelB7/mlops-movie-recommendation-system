"""
Data quality utilities for milestone 2.

Provides reusable checks for:
- Schema validation
- Null value thresholds
- Value range enforcement
- Simple drift detection against a stored statistical baseline
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
from pandas.api import types as pdt

EXPECTED_SCHEMA: Dict[str, str] = {
    "user_id": "integer",
    "movie_id": "string",
    "rating": "numeric",
    "minutes_watched": "numeric",
    "timestamp": "datetime",
    "age": "numeric",
}

# Maximum tolerated null fraction per column (defaults to 0.0 if not listed)
NULL_THRESHOLDS: Dict[str, float] = {
    "user_id": 0.0,
    "movie_id": 0.0,
    "minutes_watched": 0.0,
    "rating": 0.75,
    "timestamp": 0.05,
    "age": 0.2,
}

# Inclusive ranges for selected numeric columns
RANGE_CHECKS: Dict[str, Dict[str, Optional[float]]] = {
    "rating": {"min": 1.0, "max": 5.0},
    "minutes_watched": {"min": 0.0},
    "age": {"min": 0.0, "max": 120.0},
    "vote_average": {"min": 0.0, "max": 10.0},
    "vote_count": {"min": 0.0},
}

DRIFT_COLUMNS = ("rating", "minutes_watched", "age")


def _validate_dtype(series: pd.Series, expected: str) -> bool:
    if expected == "integer":
        return pdt.is_integer_dtype(series)
    if expected == "numeric":
        return pdt.is_numeric_dtype(series)
    if expected == "string":
        return pdt.is_string_dtype(series) or series.dtype == object
    if expected == "datetime":
        # Accept datetime dtype or strings that are largely parseable as timestamps
        if pdt.is_datetime64_any_dtype(series):
            return True
        parsed = pd.to_datetime(series, errors="coerce")
        invalid_ratio = float(parsed.isna().mean())
        return invalid_ratio <= NULL_THRESHOLDS.get("timestamp", 0.05)
    raise ValueError(f"Unknown expected dtype '{expected}'")


def check_schema(df: pd.DataFrame) -> List[str]:
    issues: List[str] = []
    for column, expected in EXPECTED_SCHEMA.items():
        if column not in df.columns:
            issues.append(f"missing column '{column}'")
            continue

        if not _validate_dtype(df[column], expected):
            issues.append(
                f"column '{column}' failed {expected} validation (dtype={df[column].dtype})"
            )
    return issues


def check_nulls(df: pd.DataFrame) -> List[str]:
    issues: List[str] = []
    for column, threshold in NULL_THRESHOLDS.items():
        if column not in df.columns:
            continue
        null_fraction = float(df[column].isna().mean())
        if null_fraction > threshold:
            issues.append(
                f"column '{column}' null fraction {null_fraction:.1%} exceeds {threshold:.1%}"
            )
    return issues


def _series_with_numeric_values(series: pd.Series) -> pd.Series:
    if pdt.is_numeric_dtype(series):
        return series
    return pd.to_numeric(series, errors="coerce")


def check_ranges(df: pd.DataFrame) -> List[str]:
    issues: List[str] = []
    for column, bounds in RANGE_CHECKS.items():
        if column not in df.columns:
            continue
        series = _series_with_numeric_values(df[column])
        if series.dropna().empty:
            continue
        min_bound = bounds.get("min")
        max_bound = bounds.get("max")
        if min_bound is not None:
            below = series.dropna() < min_bound
            if below.any():
                issues.append(
                    f"column '{column}' has {int(below.sum())} value(s) below minimum {min_bound}"
                )
        if max_bound is not None:
            above = series.dropna() > max_bound
            if above.any():
                issues.append(
                    f"column '{column}' has {int(above.sum())} value(s) above maximum {max_bound}"
                )
    return issues


def compute_reference_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for column in DRIFT_COLUMNS:
        if column not in df.columns:
            continue
        series = _series_with_numeric_values(df[column])
        stats[column] = {
            "mean": float(series.mean(skipna=True)),
            "std": float(series.std(skipna=True, ddof=0)),
            "non_null_ratio": float(series.notna().mean()),
        }
    return stats


def load_reference_stats(path: str) -> Dict[str, Dict[str, float]]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_reference_stats(path: str, stats: Dict[str, Dict[str, float]]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, sort_keys=True)


def compare_stats(
    current: Dict[str, Dict[str, float]],
    reference: Dict[str, Dict[str, float]],
    mean_threshold: float = 0.25,
    std_threshold: float = 0.4,
    null_threshold: float = 0.1,
) -> List[str]:
    issues: List[str] = []
    for column, ref_stats in reference.items():
        cur_stats = current.get(column)
        if not cur_stats:
            issues.append(f"column '{column}' missing from current stats")
            continue

        ref_mean = ref_stats.get("mean", 0.0)
        cur_mean = cur_stats.get("mean", 0.0)
        denom = abs(ref_mean) + 1e-6
        mean_delta = abs(cur_mean - ref_mean) / denom
        if mean_delta > mean_threshold:
            issues.append(
                f"column '{column}' mean drift {mean_delta:.1%} exceeds {mean_threshold:.1%}"
            )

        ref_std = ref_stats.get("std", 0.0)
        std_denom = max(abs(ref_std), 1e-6)
        std_delta = abs(cur_stats.get("std", 0.0) - ref_std) / std_denom
        if std_delta > std_threshold:
            issues.append(
                f"column '{column}' std drift {std_delta:.1%} exceeds {std_threshold:.1%}"
            )

        null_delta = abs(
            cur_stats.get("non_null_ratio", 0.0) - ref_stats.get("non_null_ratio", 0.0)
        )
        if null_delta > null_threshold:
            issues.append(
                f"column '{column}' non-null ratio drift {null_delta:.1%} exceeds {null_threshold:.1%}"
            )
    return issues


@dataclass
class QualityReport:
    schema: List[str]
    nulls: List[str]
    ranges: List[str]
    drift: List[str]

    @property
    def ok(self) -> bool:
        return not any([self.schema, self.nulls, self.ranges, self.drift])


def run_quality_checks(
    df: pd.DataFrame,
    reference_path: Optional[str] = None,
    update_reference: bool = False,
) -> QualityReport:
    schema_issues = check_schema(df)
    null_issues = check_nulls(df)
    range_issues = check_ranges(df)
    drift_issues: List[str] = []

    if reference_path:
        reference = load_reference_stats(reference_path)
        current_stats = compute_reference_stats(df)

        if not reference and update_reference:
            save_reference_stats(reference_path, current_stats)
        elif reference:
            drift_issues = compare_stats(current_stats, reference)
            if update_reference:
                save_reference_stats(reference_path, current_stats)

    return QualityReport(
        schema=schema_issues,
        nulls=null_issues,
        ranges=range_issues,
        drift=drift_issues,
    )

