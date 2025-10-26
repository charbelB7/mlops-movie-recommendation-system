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


def attribute_personalized_candidates(
    uid: int,
    attribute_popularity: Dict[str, Dict[str, List[str]]],
    user_attributes: Dict[int, Dict[str, str]],
    exclude_ids: Set[str],
    max_items: int,
) -> List[str]:
    """
    Rank fallback recommendations based on a user's demographic-like attributes.
    """
    attrs = user_attributes.get(uid)
    if not attrs:
        # fall back to "unknown" bucket if available
        attrs = {}

    scored: Dict[str, float] = {}
    priorities = (("age_bucket", 1.0), ("gender", 0.75), ("occupation", 0.5))

    for attr_name, weight in priorities:
        buckets = attribute_popularity.get(attr_name, {})
        attr_value = attrs.get(attr_name)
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


def pad_with_popularity(
    seed: List[str], global_popularity: List[str], exclude_ids: Set[str], target: int
) -> List[str]:
    """
    Pad a recommendation list with globally popular titles while avoiding duplicates.
    """
    out: List[str] = list(seed)
    blocked = set(seed) | set(exclude_ids)
    for movie_id in global_popularity:
        if movie_id in blocked:
            continue
        out.append(movie_id)
        if len(out) >= target:
            break
    return out


def blend_cold_start_candidates(
    attribute_candidates: List[str],
    global_popularity: List[str],
    seen_ids: Set[str],
    topn: int,
) -> List[str]:
    if not attribute_candidates:
        # Still need to filter out seen items from popularity
        result = []
        for movie_id in global_popularity:
            if movie_id not in seen_ids:
                result.append(movie_id)
                if len(result) >= topn:
                    break
        return result

    attr_quota = max(
        1, min(len(attribute_candidates), int(math.ceil(topn * COLD_USER_ATTR_RATIO)))
    )
    attr_seed: List[str] = []
    blocked = set(seen_ids)
    for movie_id in attribute_candidates:
        if movie_id in blocked:
            continue
        attr_seed.append(movie_id)
        blocked.add(movie_id)
        if len(attr_seed) >= attr_quota:
            break

    interleaved: List[str] = []
    attr_iter = iter(attr_seed)
    pop_iter = (movie for movie in global_popularity if movie not in blocked)

    while len(interleaved) < topn:
        try:
            movie = next(attr_iter)
            if movie not in interleaved:
                interleaved.append(movie)
        except StopIteration:
            pass

        if len(interleaved) >= topn:
            break

        try:
            movie = next(pop_iter)
        except StopIteration:
            break
        if movie not in interleaved:
            interleaved.append(movie)

    return pad_with_popularity(interleaved, global_popularity, seen_ids, topn)[:topn]


def recommend_for_user(uid: int, topn: int = 20, artifacts: Dict = None) -> List[str]:
    """
    Recommend movies for a given user ID using precomputed artifacts.

    Args:
        uid (int): The user ID.
        topn (int): Number of recommendations to return.
        artifacts (dict, optional): Model artifacts. If None, uses globally loaded artifacts.
    Returns:
        List[str]: List of recommended movie IDs.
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

    attribute_candidates: List[str] = []
    if attribute_pop:
        attribute_candidates = attribute_personalized_candidates(
            uid, attribute_pop, user_attrs, seen_movie_ids, attribute_max
        )

    if not hist:
        return blend_cold_start_candidates(
            attribute_candidates, global_pop, seen_movie_ids, topn
        )

    scores: Dict[int, float] = {}

    # For every watched item j with weight w, propagate to its neighbors
    for j, w in hist.items():
        for nb, s in sim_topK.get(j, []):
            if nb in seen_indices:
                continue
            scores[nb] = scores.get(nb, 0.0) + s * w

    if len(hist) < LOW_HISTORY_THRESHOLD and attribute_candidates:
        for rank, movie_id in enumerate(attribute_candidates[:ATTRIBUTE_BOOST_LIMIT]):
            idx = item_index.get(movie_id)
            if idx is None or idx in seen_indices:
                continue
            boost = ATTRIBUTE_BOOST_CF / math.log2(rank + 2.0)
            scores[idx] = scores.get(idx, 0.0) + boost

    if not scores:
        return blend_cold_start_candidates(
            attribute_candidates, global_pop, seen_movie_ids, topn
        )

    # Sort by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out_ids: List[str] = [index_item[i] for i, _ in ranked[:topn] if i in index_item]

    # If fewer than topn, boost with attribute candidates before falling back to popularity
    if len(out_ids) < topn and attribute_candidates:
        existing = set(out_ids) | seen_movie_ids
        added = 0
        for movie_id in attribute_candidates:
            if movie_id in existing:
                continue
            out_ids.append(movie_id)
            existing.add(movie_id)
            added += 1
            if len(out_ids) >= topn or added >= ATTRIBUTE_FILL_LIMIT:
                break

    out_ids = pad_with_popularity(out_ids, global_pop, seen_movie_ids, topn)

    return out_ids[:topn]
