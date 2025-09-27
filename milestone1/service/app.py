from flask import Flask, jsonify, Response


app = Flask(__name__)

# Placeholder movie recommendations data
MOVIE_RECOMMENDATIONS = []


@app.route('/recommend/<userid>')
def recommend_movies(userid: str) -> tuple[Response, int]:
    """
    Get movie recommendations for a given user ID.
    
    Args:
        userid (str): The user ID which must be a positive integer.
    
    Returns:
        JSON response with user_id and 20 movie recommendations
    """
    # Reject the request if it's not a valid user id
    if not userid.isdigit() or int(userid) <= 0:
        return jsonify({"error": "Invalid user ID. Must be a positive integer."}), 400

    user_id = int(userid)
    
    # For now, just return a hardcoded list of recommendations
    response = {
        "user_id": user_id,
        "recommendations": MOVIE_RECOMMENDATIONS
    }
    
    return jsonify(response), 200


@app.route('/health')
def health_check() -> tuple[Response, int]:
    """
    Quick check on whether the service is up.

    Returns:
        A simple health confirmation.
    """
    return jsonify({"status": "healthy"}), 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
