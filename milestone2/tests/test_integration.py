import pytest
import subprocess
import time
import requests
from pathlib import Path


# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def service_port():
    """
    Get the port to use for testing.
    The default is 8090 to avoid clashing with a potentially in-service service on port 8080.
    """
    return 8090


@pytest.fixture(scope="module")
def service_process(service_port):
    """
    Start the Flask service as a subprocess for integration testing.
    """
    # Get the path to the service directory
    service_dir = Path(__file__).parent.parent / "service"
    
    # Start the service process
    # Use python -u for unbuffered output
    process = subprocess.Popen(
        ["python", "-u", "app.py", "--port", str(service_port)],
        cwd=str(service_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    
    # Wait for the service to start
    max_retries = 30
    for i in range(max_retries):
        try:
            response = requests.get(f"http://localhost:{service_port}/health", timeout=1)
            if response.status_code == 200:
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.5)
    else:
        # If service didn't start, kill the process and fail
        process.kill()
        stdout, stderr = process.communicate()
        pytest.fail(f"Service failed to start within {max_retries * 0.5}s.\nStdout: {stdout}\nStderr: {stderr}")
    
    yield process
    
    # Teardown: Stop the service
    if process.poll() is None:  # If still running
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def test_health_endpoint_should_return_healthy(service_process, service_port):
    """Test the /health endpoint returns healthy status."""
    # Act
    response = requests.get(f"http://localhost:{service_port}/health")
    
    # Assert
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] in ["healthy", "degraded"]


def test_recommend_endpoint_should_return_recommendations_for_valid_user(service_process, service_port):
    """Test the /recommend endpoint returns recommendations for a valid user ID."""
    # Act
    response = requests.get(f"http://localhost:{service_port}/recommend/1")
    
    # Assert
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/plain"
    
    # Response should be a comma-separated list of movie IDs
    content = response.text
    movie_ids = content.split(",")
    
    # Should return less than 20 recommendations
    # There can technically be case where it returns 0, but the odds are slim.
    # We ignore that edge case for the purpose of testing whether the endpoint works.
    assert len(movie_ids) > 0
    assert len(movie_ids) <= 20

    # Each movie ID should be a non-empty string
    for movie_id in movie_ids:
        assert len(movie_id.strip()) > 0


def test_recommend_endpoint_should_return_error_for_invalid_user_id(service_process, service_port):
    """Test the /recommend endpoint returns 400 for invalid user ID."""
    # Act - Test with user ID 0
    response = requests.get(f"http://localhost:{service_port}/recommend/0")
    
    # Assert
    assert response.status_code == 400
    assert response.headers["Content-Type"] == "text/plain"
    assert "Invalid user ID" in response.text


def test_recommend_endpoint_should_return_error_for_negative_user_id(service_process, service_port):
    """Test the /recommend endpoint returns 400 for negative user ID."""
    # Act - Test with user ID -1
    response = requests.get(f"http://localhost:{service_port}/recommend/-1")
    
    # Assert
    assert response.status_code == 400
    assert response.headers["Content-Type"] == "text/plain"
    assert "Invalid user ID" in response.text


def test_recommend_endpoint_should_handle_different_user_ids(service_process, service_port):
    """Test the /recommend endpoint works for multiple different user IDs."""
    # Act - Test with several different user IDs
    user_ids = [1, 5, 10, 100]
    
    for uid in user_ids:
        response = requests.get(f"http://localhost:{service_port}/recommend/{uid}")
        
        # Assert
        assert response.status_code == 200
        movie_ids = response.text.split(",")

        # Should return less than 20 recommendations
        # There can technically be case where it returns 0, but the odds are slim.
        # We ignore that edge case for the purpose of testing whether the endpoint works.
        assert len(movie_ids) > 0
        assert len(movie_ids) <= 20


def test_recommend_endpoint_should_return_consistent_results(service_process, service_port):
    """Test that calling the same endpoint twice returns the same results."""
    # Act - Call the same endpoint twice
    response1 = requests.get(f"http://localhost:{service_port}/recommend/1")
    response2 = requests.get(f"http://localhost:{service_port}/recommend/1")
    
    # Assert
    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response1.text == response2.text


def test_service_should_handle_non_existent_endpoint(service_process, service_port):
    """Test that the service returns 404 for non-existent endpoints."""
    # Act
    response = requests.get(f"http://localhost:{service_port}/nonexistent")
    
    # Assert
    assert response.status_code == 404


def test_service_should_handle_concurrent_requests(service_process, service_port):
    """Test that the service can handle multiple concurrent requests."""
    import concurrent.futures
    
    # Act - Make 10 concurrent requests
    def make_request(uid):
        return requests.get(f"http://localhost:{service_port}/recommend/{uid}")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_request, i) for i in range(1, 11)]
        responses = [f.result() for f in concurrent.futures.as_completed(futures)]
    
    # Assert - All requests should succeed
    assert len(responses) == 10
    for response in responses:
        assert response.status_code == 200
        movie_ids = response.text.split(",")
        assert len(movie_ids) > 0
