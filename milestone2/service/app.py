from flask import Flask, Response, jsonify
import argparse

from artifact import get_artifacts, load_artifacts_from_path
from recommendation import recommend_for_user

DEFAULT_ARTIFACT_PATH = "artifacts/artifacts.pkl.gz"

app = Flask(__name__)


@app.route("/recommend/<userid>")
def recommend(userid: str):
    """
    Get movie recommendations for a given user ID.

    Args:
        userid (str): The user ID as a string.

    Returns:
        Response: A Flask Response object containing a CSV string of recommended movie IDs.
    """
    uid = int(userid)

    if uid <= 0:
        return"Invalid user ID", 400, {'Content-Type': 'text/plain'}

    recs = recommend_for_user(uid, topn=20)
    # Single-line, CSV of up to 20 movie IDs
    line = ",".join(recs)
    return line, 200, {'Content-Type': 'text/plain'}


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
    parser = argparse.ArgumentParser(description="Recommendation Service")
    parser.add_argument(
        "--artifact-path",
        "-a",
        default=DEFAULT_ARTIFACT_PATH,
        help=f"Path to gzip-pickled artifacts (default: {DEFAULT_ARTIFACT_PATH})",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="Port to run the service on (default: 8080)",
    )

    args = parser.parse_args()
    load_artifacts_from_path(args.artifact_path)

    app.run(host="0.0.0.0", port=args.port)
