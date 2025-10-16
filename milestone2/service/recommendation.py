from typing import Dict, List, Tuple

from artifact import get_artifacts


def recommend_for_user(uid: int, topn: int = 20) -> List[str]:
    """
    Recommend movies for a given user ID using precomputed artifacts.

    Args:
        uid (int): The user ID.
        topn (int): Number of recommendations to return.
    Returns:
        List[str]: List of recommended movie IDs.
    """
    artifacts = get_artifacts()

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