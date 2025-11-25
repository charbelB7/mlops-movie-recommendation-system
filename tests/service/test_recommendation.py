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
        "K": 2,
        "alpha": 0.7,
        "global_popularity": ["movie1", "movie2", "movie3", "movie4", "movie5"],
        "user_histories": {
            1: {0: 5.0, 1: 1.0},  # user 1 watched movie1 and movie2
            2: {2: 5.0},  # user 2 watched movie3 (also used as cold start user for attribute tests)
            3: {},  # user 3 has empty history (also used as low-activity user for attribute tests)
            4: {1: 4.0},  # user 4 watched movie2 (low-activity user with attributes)
        },
        "user_attributes": {
            2: {"age_bucket": "20s", "gender": "female", "occupation": "artist"},
            4: {"age_bucket": "20s", "gender": "female", "occupation": "artist"},
        },
        "attribute_popularity": {
            "age_bucket": {
                "20s": ["movie2", "movie3"],
                "unknown": ["movie1", "movie2", "movie3"],
            },
            "gender": {
                "female": ["movie2"],
                "unknown": ["movie1", "movie2", "movie3"],
            },
            "occupation": {
                "artist": ["movie3"],
                "unknown": ["movie1", "movie2", "movie3"],
            },
        },
        "artifact_metadata": {"attribute_topk": 5},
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

def test_recommend_for_user_should_use_attribute_fallback_for_cold_start_user(
    sample_artifacts,
):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 2 is a cold start user with attributes (watched movie3)
        result = recommendation.recommend_for_user(uid=2, topn=3)

    # Assert
    assert "movie2" in result
    assert "movie3" not in result  # already watched
    assert len(result) == 3


def test_recommend_for_user_should_boost_with_attributes_for_low_history_user(
    sample_artifacts,
):
    # Arrange
    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 4 has low history (watched movie2)
        result = recommendation.recommend_for_user(uid=4, topn=3)

    # Assert
    assert "movie3" in result  # attribute candidate injected
    assert "movie2" not in result  # already watched


def test_recommend_by_attributes_should_handle_empty_movie_list():
    # Arrange - attribute bucket exists but has empty movie list
    sample_artifacts = {
        "item_index": {"movie1": 0},
        "index_item": {0: "movie1"},
        "sim_topK": {},
        "global_popularity": ["movie1"],
        "user_histories": {},
        "user_attributes": {
            5: {"age_bucket": "30s", "gender": "male", "occupation": "engineer"}
        },
        "attribute_popularity": {
            "age_bucket": {
                "30s": [],  # Empty movie list - triggers line 50
                "unknown": ["movie1"],
            },
            "gender": {"male": [], "unknown": ["movie1"]},
            "occupation": {"engineer": [], "unknown": ["movie1"]},
        },
        "artifact_metadata": {"attribute_topk": 5},
    }

    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user 5 with attributes but empty movie lists
        result = recommendation.recommend_for_user(uid=5, topn=3)

    # Assert - should fall back to popularity
    assert result == ["movie1"]


def test_recommend_by_attributes_should_return_empty_when_no_matches():
    # Arrange - all movies excluded
    sample_artifacts = {
        "item_index": {"movie1": 0},
        "index_item": {0: "movie1"},
        "sim_topK": {},
        "global_popularity": ["movie1"],
        "user_histories": {1: {0: 5.0}},  # user watched movie1， meaning there's no other movie left to recommend
        "user_attributes": {
            1: {"age_bucket": "40s", "gender": "female", "occupation": "doctor"}
        },
        "attribute_popularity": {
            "age_bucket": {"40s": ["movie1"], "unknown": ["movie1"]},
            "gender": {"female": ["movie1"], "unknown": ["movie1"]},
            "occupation": {"doctor": ["movie1"], "unknown": ["movie1"]},
        },
        "artifact_metadata": {"attribute_topk": 5},
    }

    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - user with attributes, but all attribute recommendations are already watched
        # This triggers line 60 (return [] when scored dict is empty)
        result = recommendation.recommend_for_user(uid=1, topn=3)

    # Assert - should return empty since only movie is already watched
    assert result == []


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


def test_recommend_for_user_should_use_default_topn_20_when_not_provided():
    # Arrange
    sample_artifacts = {
        "item_index": {f"movie{i}": i - 1 for i in range(1, 26)},
        "index_item": {i - 1: f"movie{i}" for i in range(1, 26)},
        "sim_topK": {},
        "global_popularity": [f"movie{i}" for i in range(1, 26)],
        "user_histories": {},  # new user
        "user_attributes": {},
        "attribute_popularity": {},
        "artifact_metadata": {},
    }

    with patch("recommendation.get_artifacts", return_value=sample_artifacts):
        # Act - call without topn parameter
        result = recommendation.recommend_for_user(uid=999)

    # Assert
    # Should use default topn=20
    assert len(result) == 20
    assert result == [f"movie{i}" for i in range(1, 21)]  # top 20 popular movies