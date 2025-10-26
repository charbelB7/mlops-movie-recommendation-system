import os

from flask import Flask, Response, jsonify, request
import argparse

try:
    from .artifact import get_artifacts, load_artifacts_from_path
    from .recommendation import recommend_for_user
except ImportError:  # pragma: no cover - fallback when running as script
    from artifact import get_artifacts, load_artifacts_from_path
    from recommendation import recommend_for_user

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from time import time


app = Flask(__name__)

# Get service version from environment variable, default to 'v1' for backward compatibility
SERVICE_VERSION = os.environ.get('SERVICE_VERSION', 'v1')

# Service Health Metrics
REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests', ['service', 'endpoint', 'method', 'status'])
REQUEST_LATENCY = Histogram('http_request_latency_seconds', 'Request latency', ['service', 'endpoint'])
RECOMMENDATION_ERRORS = Counter('recommendation_errors_total', 'Failed recommendations', ['service', 'error_type'])


@app.route('/metrics')
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/recommend/<userid>")
def recommend(userid: str):
    """
    Get movie recommendations for a given user ID.

    Args:
        userid (str): The user ID as a string.

    Returns:
        Response: A Flask Response object containing a CSV string of recommended movie IDs.
    """
    start_time = time()
    endpoint = request.path
    method = request.method
    
    try:
        uid = int(userid)
        
        # Validate user ID
        if uid<=0 or uid > 1000000:
            latency = time() - start_time
            REQUEST_COUNT.labels(service=SERVICE_VERSION, endpoint=endpoint, method=method, status='400').inc()
            REQUEST_LATENCY.labels(service=SERVICE_VERSION, endpoint=endpoint).observe(latency)
            RECOMMENDATION_ERRORS.labels(service=SERVICE_VERSION, error_type='invalid_user_id').inc()
            return "Invalid user ID", 400, {'Content-Type': 'text/plain'}
        
        # Get recommendations
        recs = recommend_for_user(uid, topn=20)
        
        # Track successful request metrics
        latency = time() - start_time
        REQUEST_COUNT.labels(service=SERVICE_VERSION, endpoint=endpoint, method=method, status='200').inc()
        REQUEST_LATENCY.labels(service=SERVICE_VERSION, endpoint=endpoint).observe(latency)
        
        # Single-line, CSV of up to 20 movie IDs
        line = ",".join(recs)
        return line, 200, {'Content-Type': 'text/plain'}
        
    except ValueError:
        # Handle invalid user ID format (non-numeric)
        latency = time() - start_time
        REQUEST_COUNT.labels(service=SERVICE_VERSION, endpoint=endpoint, method=method, status='400').inc()
        REQUEST_LATENCY.labels(service=SERVICE_VERSION, endpoint=endpoint).observe(latency)
        RECOMMENDATION_ERRORS.labels(service=SERVICE_VERSION, error_type='invalid_user_id').inc()
        return "Invalid user ID", 400, {'Content-Type': 'text/plain'}
        
    except Exception as e:
        # Track internal error metrics
        latency = time() - start_time
        REQUEST_COUNT.labels(service=SERVICE_VERSION, endpoint=endpoint, method=method, status='500').inc()
        REQUEST_LATENCY.labels(service=SERVICE_VERSION, endpoint=endpoint).observe(latency)
        RECOMMENDATION_ERRORS.labels(service=SERVICE_VERSION, error_type='internal_error').inc()
        raise e


@app.route("/health")
def health_check():
    """
    Health check endpoint.

    Returns:
        JSON response indicating service health.
    """
    ok = get_artifacts() is not None
    return jsonify({"status": "healthy" if ok else "degraded"}), 200


if __name__ == "__main__":
    if 'ARTIFACT_PATH' not in os.environ:
        raise ValueError("ARTIFACT_PATH environment variable not set")

    parser = argparse.ArgumentParser(description="Recommendation Service")
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="Port to run the service on (default: 8080)",
    )


    args = parser.parse_args()
    load_artifacts_from_path(os.environ['ARTIFACT_PATH'])

    app.run(host="0.0.0.0", port=args.port)
