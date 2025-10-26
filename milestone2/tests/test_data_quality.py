import json
import pandas as pd
import pytest
import data_quality as dq


# Mark all tests in this module as unit tests
pytestmark = pytest.mark.unit


def test_check_schema_detects_missing_and_invalid_types():
    df = pd.DataFrame(
        {
            "user_id": [1.5],  # float instead of int
            "movie_id": ["m1"],
            "rating": ["4.0"],  # string instead of numeric
            # minutes_watched column intentionally omitted
            "timestamp": ["not-a-timestamp"],
            "age": [25],
        }
    )

    issues = dq.check_schema(df)

    assert len(issues) == 4, f"Expected 4 issues but got {len(issues)}: {issues}"

    # Check that each expected issue type is present (exact match)
    issue_set = set(issues)

    expected_issues = {
        "missing column 'minutes_watched'",
        "column 'user_id' failed integer validation (dtype=float64)",
        "column 'rating' failed numeric validation (dtype=object)",
        "column 'timestamp' failed datetime validation (dtype=object)",
    }

    assert (
        issue_set == expected_issues
    ), f"Issue mismatch.\nExpected: {expected_issues}\nActual: {issue_set}"


def test_check_nulls_thresholds_raise_flags():
    df = pd.DataFrame(
        {
            "user_id": [1, None, 3],
            "movie_id": ["m1", "m2", None],
            "minutes_watched": [10, None, 20],
            "rating": [None, None, 4.0],
            "timestamp": ["2025-01-01", None, "2025-01-03"],
            "age": [25, None, 30],
        }
    )

    issues = dq.check_nulls(df)

    assert any("user_id" in issue for issue in issues)
    assert any("movie_id" in issue for issue in issues)
    assert any("minutes_watched" in issue for issue in issues)
    assert any("timestamp" in issue for issue in issues)


def test_check_ranges_flags_outliers():
    df = pd.DataFrame(
        {
            "rating": [1, 6],  # 6 above max
            "minutes_watched": [-5, 30],  # -5 below min
            "age": [25, 150],  # 150 above max
            "vote_average": [11, 5],  # 11 above max
            "vote_count": [-1, 10],  # -1 below min
        }
    )

    issues = dq.check_ranges(df)

    assert any("rating" in issue for issue in issues)
    assert any("minutes_watched" in issue for issue in issues)
    assert any("age" in issue for issue in issues)
    assert any("vote_average" in issue for issue in issues)
    assert any("vote_count" in issue for issue in issues)


def test_compare_stats_detects_drift():
    baseline_df = pd.DataFrame(
        {
            "rating": [4.0, 4.5, 5.0],
            "minutes_watched": [60, 55, 70],
            "age": [25, 26, 27],
        }
    )
    reference = dq.compute_reference_stats(baseline_df)

    # Current dataset with significantly lower ratings and watch time
    current_df = pd.DataFrame(
        {
            "rating": [1.0, 1.5, 2.0],
            "minutes_watched": [10, 20, 15],
            "age": [25, 26, 27],
        }
    )
    current = dq.compute_reference_stats(current_df)

    issues = dq.compare_stats(
        current,
        reference,
        mean_threshold=0.1,
        std_threshold=0.1,
        null_threshold=0.05,
    )

    assert any("rating" in issue for issue in issues)
    assert any("minutes_watched" in issue for issue in issues)


def test_run_quality_checks_updates_reference(tmp_path):
    df = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": ["m1", "m2"],
            "rating": [4.0, 5.0],
            "minutes_watched": [50, 60],
            "timestamp": ["2025-01-01", "2025-01-02"],
            "age": [25, 30],
        }
    )

    reference_path = tmp_path / "reference.json"

    report = dq.run_quality_checks(
        df, reference_path=str(reference_path), update_reference=True
    )

    assert report.ok
    assert reference_path.exists()

    saved = json.loads(reference_path.read_text(encoding="utf-8"))
    assert "rating" in saved
    assert "minutes_watched" in saved
