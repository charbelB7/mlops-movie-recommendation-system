from __future__ import annotations
from flask import Flask, Response, jsonify
import gzip, pickle
from typing import Dict, List, Tuple

ARTIFACT_PATH = "artifacts/item_cf_artifacts.pkl.gz"

app = Flask(__name__)

# Load artifacts at startup
artifacts = None
try:
    with gzip.open(ARTIFACT_PATH, "rb") as f:
        artifacts = pickle.load(f)
    app.logger.info(f"Loaded artifacts from {ARTIFACT_PATH}")
except Exception as e:
    app.logger.error(f"Failed to load artifacts: {e}")


def _recommend_for_user(uid: int, topn: int = 20) -> List[str]:
    """
    Recommend movies for a given user ID using precomputed artifacts.
    Args:
        uid (int): The user ID.
        topn (int): Number of recommendations to return.
    Returns:
        List[str]: List of recommended movie IDs.
    """
    if not artifacts:
        return []
    item_index: Dict[str, int] = artifacts["item_index"]
    index_item: Dict[int, str] = artifacts["index_item"]
    sim_topK: Dict[int, List[Tuple[int, float]]] = artifacts["sim_topK"]
    global_pop = artifacts["global_popularity"]
    histories: Dict[int, Dict[int, float]] = artifacts["user_histories"]

    hist = histories.get(uid, {})
    if not hist:
        # Cold start -> popularity
        return global_pop[:topn]

    scores: Dict[int, float] = {}
    seen = set(hist.keys())
    # For every watched item j with weight w, propagate to its neighbors
    for j, w in hist.items():
        for nb, s in sim_topK.get(j, []):
            if nb in seen:
                continue
            scores[nb] = scores.get(nb, 0.0) + s * w

    if not scores:
        # No neighbors found -> fallback
        # remove seen from popularity
        pop = [m for m in global_pop if item_index.get(m) not in seen]
        return pop[:topn]

    # Sort by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out_ids: List[str] = [index_item[i] for i, _ in ranked[:topn]]
    # If fewer than topn, pad with popularity (excluding already included and seen)
    if len(out_ids) < topn:
        have = set(out_ids) | {index_item[i] for i in seen}
        for m in global_pop:
            if m not in have:
                out_ids.append(m)
            if len(out_ids) >= topn:
                break
    return out_ids[:topn]


@app.route("/recommend/<userid>")
def recommend_movies(userid: str):
    """
    Get movie recommendations for a given user ID.

    Args:
        userid (str): The user ID as a string.

    Returns:
        Response: A Flask Response object containing a CSV string of recommended movie IDs.

    """
    try:
        uid = int(userid)
        if uid <= 0:
            raise ValueError
    except Exception:
        return Response("[]", status=400, mimetype="text/plain")

    recs = _recommend_for_user(uid, topn=20)
    # Single-line, CSV of up to 20 movie IDs
    line = ",".join(recs)
    return Response(line, status=200, mimetype="text/plain")


@app.route("/health")
def health_check():
    """
    Health check endpoint.

    Returns:
        JSON response indicating service health.
    """
    ok = artifacts is not None
    return jsonify({"status": "healthy" if ok else "degraded"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
