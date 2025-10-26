import pytest
from unittest.mock import patch

import recommendation  # works because of pytest.ini configuration


# Mark all tests in this module as unit tests
pytestmark = pytest.mark.unit


@pytest.fixture
def sample_artifacts():
    """Create sample artifacts for testing."""
    return {
        "item_index": {
            "movie1": 0,
            "movie2": 1,
            "movie3": 2,
            "movie4": 3,
            "movie5": 4,
        },
        "index_item": {
            0: "movie1",
            1: "movie2",
            2: "movie3",
            3: "movie4",
            4: "movie5",
        },
        "sim_topK": {
            0: [(1, 0.9), (2, 0.8)],  # movie1 similar to movie2, movie3
            1: [(0, 0.9), (3, 0.7)],  # movie2 similar to movie1, movie4
            2: [(0, 0.8), (4, 0.6)],  # movie3 similar to movie1, movie5
            3: [(1, 0.7), (4, 0.5)],  # movie4 similar to movie2, movie5
            4: [(2, 0.6), (3, 0.5)],  # movie5 similar to movie3, movie4
        },
        "global_popularity": ["movie1", "movie2", "movie3", "movie4", "movie5"],
        "user_histories": {
            1: {0: 5.0, 1: 1.0},  # user 1 watched movie1 and movie2
            2: {2: 5.0},  # user 2 watched movie3
            3: {},  # user 3 has empty history
        },
    }


def test_recommend_for_user_should_return_empty_list_when_no_artifacts():
    # Arrange
    with patch("recommendation.get_artifacts", return_value=None):
        # Act
        result = recommendation.recommend_for_user(uid=1, topn=5)

    # Assert
    assert result == []


def test_recommend_for_user_should_return_empty_list_when_artifacts_empty():
    # Arrange
    with patch("recommendation.get_artifacts", return_value={}):
        # Act
        result = recommendation.recommend_for_user(uid=1, topn=5)

    # Assert
    assert result == []


def test_recommend_for_user_should_return_popularity_for_new_user(sample_artifacts):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 999 doesn't exist in user_histories
        result = recommendation.recommend_for_user(uid=999, topn=3)

    # Assert
    assert result == ["movie1", "movie2", "movie3"]
    assert len(result) == 3


def test_recommend_for_user_should_return_popularity_for_empty_history_user(
    sample_artifacts,
):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 3 has empty history
        result = recommendation.recommend_for_user(uid=3, topn=3)

    # Assert
    assert result == ["movie1", "movie2", "movie3"]
    assert len(result) == 3


def test_recommend_for_user_should_recommend_based_on_history(sample_artifacts):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 1 watched movie1 (index 0) and movie2 (index 1)
        # movie1 is similar to movie2 (0.9) and movie3 (0.8)
        # movie2 is similar to movie1 (0.9) and movie4 (0.7)
        # Since user already watched movie1 and movie2, should recommend movie3, movie4 and then movie5 from popularity
        result = recommendation.recommend_for_user(uid=1, topn=5)

    # Assert
    assert result == ["movie3", "movie4", "movie5"]


def test_recommend_for_user_should_respect_topn_parameter(sample_artifacts):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act
        result_2 = recommendation.recommend_for_user(uid=1, topn=2)
        result_10 = recommendation.recommend_for_user(uid=1, topn=10)

    # Assert
    assert len(result_2) == 2
    # Should pad with popularity if needed, but total items = 5, user watched 2, so max = 3
    assert len(result_10) <= 5  # Can't exceed total available movies


def test_recommend_for_user_should_aggregate_scores_from_multiple_watched_items(
    sample_artifacts,
):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 1 watched movie1 (weight 1.0) and movie2 (weight 0.5)
        # movie1 neighbors: movie2(0.9), movie3(0.8)
        # movie2 neighbors: movie1(0.9), movie4(0.7)
        # Scores: movie3: 0.8*1.0=0.8, movie4: 0.7*0.5=0.35
        result = recommendation.recommend_for_user(uid=1, topn=5)

    # Assert
    assert len(result) > 0
    # movie3 should rank higher than movie4 due to higher aggregated score
    if "movie3" in result and "movie4" in result:
        assert result.index("movie3") < result.index("movie4")


def test_recommend_for_user_should_use_default_topn_20():
    # Arrange
    sample_artifacts = {
        "item_index": {"movie1": 0},
        "index_item": {0: "movie1"},
        "sim_topK": {},
        "global_popularity": ["movie1"],
        "user_histories": {},
    }

    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - call without topn parameter
        result = recommendation.recommend_for_user(uid=999)

    # Assert
    # Should use default topn=20, but only 1 movie available
    assert len(result) == 1


def test_recommend_for_user_should_handle_user_with_items_not_in_sim_graph(
    sample_artifacts,
):
    # Arrange
    artifacts_with_missing_sim = sample_artifacts.copy()
    # User watched item 0, but item 0 not in sim_topK
    artifacts_with_missing_sim["sim_topK"] = {
        1: [(3, 0.7)],
        2: [(4, 0.6)],
    }
    artifacts_with_missing_sim["user_histories"] = {
        1: {0: 1.0},  # User watched movie1, but movie1 not in sim_topK
    }

    with patch("recommendation.get_artifacts", return_value=artifacts_with_missing_sim):
        # Act
        result = recommendation.recommend_for_user(uid=1, topn=3)

    # Assert
    # Should fallback to popularity when no scores are computed
    assert len(result) == 3
    assert "movie1" not in result  # Already watched


def test_recommend_for_user_should_break_when_padding_reaches_topn():
    # Arrange - Create scenario where CF produces 1 result and we need to pad to exactly topn
    artifacts = {
        "item_index": {
            "movie1": 0,
            "movie2": 1,
            "movie3": 2,
            "movie4": 3,
        },
        "index_item": {
            0: "movie1",
            1: "movie2",
            2: "movie3",
            3: "movie4",
        },
        "sim_topK": {
            0: [(1, 0.9)],  # movie1 only similar to movie2
        },
        "global_popularity": ["movie1", "movie2", "movie3", "movie4"],
        "user_histories": {
            1: {0: 1.0},  # user 1 watched movie1
        },
    }

    with patch("recommendation.get_artifacts", return_value=artifacts):
        # Act - Request topn=3, CF will produce 1 result (movie2), then pad with 2 more
        result = recommendation.recommend_for_user(uid=1, topn=3)

    # Assert
    assert len(result) == 3
    assert result[0] == "movie2"  # From CF
    assert "movie1" not in result  # Already watched
    # movie3 and movie4 should be padded from popularity
    assert "movie3" in result
    assert "movie4" in result


# Additional tests for attribute-based recommendations
def make_fake_artifacts_with_attributes():
    """Create artifacts with user attributes for testing attribute-based recommendations."""
    return {
        "item_index": {"m1": 0, "m2": 1, "m3": 2},
        "index_item": {0: "m1", 1: "m2", 2: "m3"},
        "sim_topK": {
            0: [(1, 0.9), (2, 0.1)],
            1: [(0, 0.9)],
            2: [(0, 0.1)],
        },
        "K": 2,
        "alpha": 0.7,
        "global_popularity": ["m3", "m2", "m1"],
        "user_histories": {
            1: {0: 5.0},
            3: {1: 4.0},  # low-activity user used in tests
        },
        "user_attributes": {
            2: {"age_bucket": "20s", "gender": "female", "occupation": "artist"},
            3: {"age_bucket": "20s", "gender": "female", "occupation": "artist"},
        },
        "attribute_popularity": {
            "age_bucket": {"20s": ["m2", "m3"], "unknown": ["m3", "m1"]},
            "gender": {"female": ["m2"], "unknown": ["m3"]},
            "occupation": {"artist": ["m3"], "unknown": ["m3"]},
        },
        "artifact_metadata": {"attribute_topk": 5},
    }


def test_attribute_fallback_used_for_cold_start_user():
    """Test that attribute-based recommendations are used for cold start users."""
    # Arrange
    fake = make_fake_artifacts_with_attributes()

    with patch("recommendation.get_artifacts", return_value=fake):
        # Act - user 2 is a cold start user with attributes
        recs = recommendation.recommend_for_user(2, topn=3)

    # Assert
    assert recs[0] == "m2"
    assert "m3" in recs
    assert len(recs) == 3


def test_low_history_user_gets_attribute_boosted_recommendations():
    """Test that users with low history get attribute-boosted recommendations."""
    # Arrange
    fake = make_fake_artifacts_with_attributes()

    with patch("recommendation.get_artifacts", return_value=fake):
        # Act - user 3 has low history
        recs = recommendation.recommend_for_user(3, topn=3)

    # Assert
    assert "m3" in recs  # attribute candidate injected
    assert "m2" not in recs  # already watched
