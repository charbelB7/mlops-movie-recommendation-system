import pytest
import gzip
import pickle

import artifact  # works because of pytest.ini configuration


# Mark all tests in this module as unit tests
pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def run_around_tests():
    # Setup: Reset artifacts before each test
    artifact.artifacts = None
    yield
    # Teardown: Reset artifacts after each test
    artifact.artifacts = None


def test_get_artifacts_should_return_artifacts_if_loaded():
    # Arrange
    fake_artifacts = {'foo': 'bar'}
    artifact.artifacts = fake_artifacts

    # Act
    result = artifact.get_artifacts()

    # Assert
    assert result is fake_artifacts


def test_get_artifacts_should_return_none_if_not_loaded():
    # Arrange
    artifact.artifacts = None

    # Act
    result = artifact.get_artifacts()

    # Assert
    assert result is None


def test_load_artifacts_from_path_should_unzip_and_load_artifacts(tmp_path):
    # Arrange
    fake_artifacts = {'key': 'value'}
    file_path = tmp_path / "artifacts.pkl.gz"
    with gzip.open(file_path, "wb") as f:
        pickle.dump(fake_artifacts, f)

    # Act
    artifact.load_artifacts_from_path(str(file_path))

    # Assert
    assert artifact.artifacts == fake_artifacts


def test_load_artifacts_from_path_should_raise_exception_on_invalid_file(tmp_path):
    # Act & Assert
    with pytest.raises(Exception):
        artifact.load_artifacts_from_path("non_existent_file.pkl.gz")

    assert artifact.artifacts is None