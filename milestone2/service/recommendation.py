from typing import Dict, List, Set, Tuple
import math

try:
    from .artifact import get_artifacts
except ImportError:  # pragma: no cover - fallback when running as script
    from artifact import get_artifacts

LOW_HISTORY_THRESHOLD = 3
ATTRIBUTE_BOOST_CF = 0.3
ATTRIBUTE_BOOST_LIMIT = 8
ATTRIBUTE_FILL_LIMIT = 4
COLD_USER_ATTR_RATIO = 0.4

# Arbitrarily defined priorities and weights for attributes.
DEMOGRAPHIC_BUCKET_PRIORITIES = (("age_bucket", 1.0), ("gender", 0.75), ("occupation", 0.5))


def _recommend_by_attributes(
    user_attributes: Dict[str, str],
    popularity_by_attribute_buckets: Dict[str, Dict[str, List[str]]],
    exclude_ids: Set[str],
    max_items: int,
) -> List[str]:
    """
    Rank recommendations based on a user's demographic attributes.
    Args:
        user_attributes: The user's demographic attributes.
        popularity_by_attribute_buckets: Precomputed popular movies for each attribute bucket.
        exclude_ids: Set of movie IDs to exclude from recommendations, such as those already seen by the user.
        max_items: Maximum number of recommendations to return.
    Returns:
        List of recommended movie IDs.
    """
    scored: Dict[str, float] = {}

    for attr_name, weight in DEMOGRAPHIC_BUCKET_PRIORITIES:
        buckets = popularity_by_attribute_buckets.get(attr_name, {})
        attr_value = user_attributes.get(attr_name)
        candidates = []
        if attr_value:
            candidates.append(attr_value)
        # always consider "unknown" bucket to avoid empty lists
        if "unknown" in buckets:
            candidates.append("unknown")

        for value in candidates:
            movies = buckets.get(value)
            if not movies:
                continue
            for rank, movie_id in enumerate(movies):
                if movie_id in exclude_ids:
                    continue
                score = weight / (rank + 1.0)
                current = scored.get(movie_id, 0.0)
                if score > current:
                    scored[movie_id] = score

    if not scored:
        return []

    ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
    return [movie_id for movie_id, _ in ranked[:max_items]]


def _pad_with_popular_recommendations(
    seed: List[str],
    global_popularity: List[str],
    exclude_ids: Set[str],
    target: int
) -> List[str]:
    """
    Pad a recommendation list if it does not already reach the target length.
    The remaining slots are filled with globally popular items.

    Args:
        seed: Initial list of recommended movie IDs.
        global_popularity: List of globally popular movie IDs in decreasing order of popularity.
        exclude_ids: Set of movie IDs to exclude, such as those already seen by the user.
        target: Desired length of the output list.

    Returns:
        Padded list of recommended movie IDs of the desired length.
    """
    out: List[str] = list(seed)
    blocked = set(seed) | set(exclude_ids)
    for movie_id in global_popularity:
        if len(out) >= target:
            break
        if movie_id in blocked:
            continue
        out.append(movie_id)

    return out


def recommend_for_user(uid: int, topn: int = 20, artifacts: Dict = None) -> List[str]:
    """
    Recommend movies for a given user ID using precomputed artifacts.

    Args:
        uid: The user ID.
        topn: Number of recommendations to return.
        artifacts: Model artifacts. If None, uses globally loaded artifacts.
    Returns:
        List of recommended movie IDs.
    """
    if artifacts is None:
        artifacts = get_artifacts()

    if not artifacts:
        return []

    item_index: Dict[str, int] = artifacts.get("item_index", {})
    index_item: Dict[int, str] = artifacts.get("index_item", {})
    sim_topK: Dict[int, List[Tuple[int, float]]] = artifacts.get("sim_topK", {})
    global_pop: List[str] = artifacts.get("global_popularity", [])
    histories: Dict[int, Dict[int, float]] = artifacts.get("user_histories", {})
    user_attrs: Dict[int, Dict[str, str]] = artifacts.get("user_attributes", {})
    attribute_pop: Dict[str, Dict[str, List[str]]] = artifacts.get(
        "attribute_popularity", {}
    )
    metadata = artifacts.get("artifact_metadata", {})

    hist = histories.get(uid, {})
    seen_indices = set(hist.keys())
    seen_movie_ids = {
        movie_id for idx, movie_id in index_item.items() if idx in seen_indices
    }

    # Determine how many attribute-based suggestions we can draw on.
    attr_cap = metadata.get("attribute_topk")
    if isinstance(attr_cap, int) and attr_cap > 0:
        attribute_max = max(topn, min(attr_cap, topn * 5))
    else:
        attribute_max = topn * 3

    popular_movies_for_user_attributes: List[str] = []
    if attribute_pop:
        popular_movies_for_user_attributes = _recommend_by_attributes(
            user_attrs.get(uid, {}), attribute_pop, seen_movie_ids, attribute_max
        )

    if not hist:
        return _pad_with_popular_recommendations(
            popular_movies_for_user_attributes, global_pop, seen_movie_ids, topn
        )[:topn]

    scores: Dict[int, float] = {}

    # For every watched item j with weight w, propagate to its neighbors
    for j, w in hist.items():
        for nb, s in sim_topK.get(j, []):
            if nb in seen_indices:
                continue
            scores[nb] = scores.get(nb, 0.0) + s * w

    if len(hist) < LOW_HISTORY_THRESHOLD and popular_movies_for_user_attributes:
        for rank, movie_id in enumerate(popular_movies_for_user_attributes[:ATTRIBUTE_BOOST_LIMIT]):
            idx = item_index.get(movie_id)
            boost = ATTRIBUTE_BOOST_CF / math.log2(rank + 2.0)
            scores[idx] = scores.get(idx, 0.0) + boost

    if not scores:
        return _pad_with_popular_recommendations(
            popular_movies_for_user_attributes, global_pop, seen_movie_ids, topn
        )[:topn]

    # Sort by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out_ids: List[str] = [index_item[i] for i, _ in ranked[:topn] if i in index_item]

    out_ids = _pad_with_popular_recommendations(out_ids, global_pop, seen_movie_ids, topn)

    return out_ids[:topn]
