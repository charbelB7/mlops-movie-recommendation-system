import os
import argparse
from time import time
from datetime import datetime

from flask import Flask, Response, jsonify, request
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from artifact import get_artifacts, load_artifacts_from_path
from recommendation import recommend_for_user

app = Flask(__name__)

# Get service version from environment variable, default to '1.0.0' for backward compatibility
SERVICE_VERSION = os.environ.get('SERVICE_VERSION', '1.0.0')

# Get service name ('service_a' or 'service_b')
SERVICE_NAME = os.environ.get('SERVICE_NAME')

# Log file for recommendation requests
RECOMMENDATION_LOG_FILE = os.environ.get('RECOMMENDATION_LOG_FILE', './recommendation_requests.log')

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
        
        # Log the recommendation request
        try:
            timestamp = datetime.now().isoformat()
            log_line = f"{timestamp},{uid},{SERVICE_VERSION},{','.join(recs)}\n"
            with open(RECOMMENDATION_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(log_line)
        except Exception as log_error:
            # Don't fail the request if logging fails
            print(f"Warning: Failed to log recommendation: {log_error}")
        
        # Single-line, CSV of up to 20 movie IDs
        line = ",".join(recs)

        # Add provenance data as headers to response
        response = Response(line, mimetype='text/plain')
        response.headers['Service-Name'] = SERVICE_NAME
        response.headers['Service-Version'] = SERVICE_VERSION
        return response, 200
        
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


@app.route("/version")
def version():
    """
    Get the service version and deployment metadata.

    Returns:
        JSON response containing the service version number and artifact path.
    """
    return jsonify({
        "version": SERVICE_VERSION,
        "artifact_path": os.environ.get("ARTIFACT_PATH"),
    }), 200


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
    try:
        load_artifacts_from_path(os.environ['ARTIFACT_PATH'])
    except Exception as e:
        raise RuntimeError(f"Failed to load artifacts from path '{os.environ['ARTIFACT_PATH']}': {e}") from e

    app.run(host="0.0.0.0", port=args.port)
