from typing import Dict, List, Set, Tuple, Optional, Any
import math
import numpy as np
import torch

try:
    from .artifact import get_artifacts
    # Try importing from model package (works if root is in path)
    from model.ml_model import HybridRecModel
except ImportError:
    # Fallback: add parent directory to path and try again
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from artifact import get_artifacts
    from model.ml_model import HybridRecModel

LOW_HISTORY_THRESHOLD = 3
ATTRIBUTE_BOOST_CF = 0.3
ATTRIBUTE_BOOST_LIMIT = 8
ATTRIBUTE_FILL_LIMIT = 4
COLD_USER_ATTR_RATIO = 0.4
ATTRIBUTE_BOOST_ML = 0.25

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


class DualModelRecommender:
    def __init__(
        self,
        artifacts: Dict[str, Any],
        device: Optional[torch.device] = None,
        batch_size: int = 1024, # Smaller batch size for inference service
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.batch_size = batch_size
        self.attribute_boost = ATTRIBUTE_BOOST_ML

        # Initialize Warm Model
        warm_config = artifacts["warm_model"]["config"]
        self.warm_model = HybridRecModel(**warm_config)
        self.warm_model.load_state_dict(artifacts["warm_model"]["state_dict"])
        self.warm_model.to(self.device)
        self.warm_model.eval()

        # Initialize Cold Model
        cold_config = artifacts["cold_model"]["config"]
        self.cold_model = HybridRecModel(**cold_config)
        self.cold_model.load_state_dict(artifacts["cold_model"]["state_dict"])
        self.cold_model.to(self.device)
        self.cold_model.eval()

        indices = artifacts["indices"]
        self.user_index = {int(k): int(v) for k, v in indices["user"].items()}
        self.item_index = {str(k): int(v) for k, v in indices["item"].items()}
        self.index_item = {int(k): str(v) for k, v in artifacts["index_item"].items()}
        self.age_index = {str(k): int(v) for k, v in indices["age"].items()}
        self.gender_index = {str(k): int(v) for k, v in indices["gender"].items()}
        self.occupation_index = {
            str(k): int(v) for k, v in indices["occupation"].items()
        }
        self.unknown_user = int(indices.get("unknown_user", 0))
        self.unknown_age = int(indices.get("unknown_age", 0))
        self.unknown_gender = int(indices.get("unknown_gender", 0))
        self.unknown_occupation = int(indices.get("unknown_occupation", 0))

        self.user_attributes: Dict[int, Dict[str, str]] = {
            int(uid): {k: str(v) for k, v in attrs.items()}
            for uid, attrs in artifacts.get("user_attributes", {}).items()
        }
        self.attribute_popularity: Dict[str, Dict[str, List[str]]] = artifacts.get(
            "attribute_popularity", {}
        )
        self.global_popularity: List[str] = list(artifacts.get("global_popularity", []))
        self.user_histories: Dict[int, Dict[int, float]] = {
            int(uid): {int(item_idx): float(score) for item_idx, score in hist.items()}
            for uid, hist in artifacts.get("user_histories", {}).items()
        }

        item_features = artifacts.get("item_features")
        if isinstance(item_features, np.ndarray):
            feature_tensor = torch.from_numpy(item_features)
        else:
            feature_tensor = torch.tensor(item_features, dtype=torch.float32)
        self.item_features = feature_tensor.to(self.device, dtype=torch.float32)
        self.num_items = self.item_features.shape[0]
        self.all_items = torch.arange(self.num_items, device=self.device)

    def _attr_indices(self, uid: int) -> Tuple[int, int, int]:
        attrs = self.user_attributes.get(uid, {})
        age_idx = self.age_index.get(
            attrs.get("age_bucket", "unknown"), self.unknown_age
        )
        gender_idx = self.gender_index.get(
            attrs.get("gender", "unknown"), self.unknown_gender
        )
        occupation_idx = self.occupation_index.get(
            attrs.get("occupation", "unknown"), self.unknown_occupation
        )
        return age_idx, gender_idx, occupation_idx

    def recommend(self, uid: int, topn: int) -> List[str]:
        hist = self.user_histories.get(uid, {})
        seen_indices = set(hist.keys())
        seen_movie_ids = {
            self.index_item[idx] for idx in seen_indices if idx in self.index_item
        }

        # Router Logic
        is_cold = len(hist) < LOW_HISTORY_THRESHOLD
        model = self.cold_model if is_cold else self.warm_model
        
        if is_cold:
            user_idx = self.unknown_user
        else:
            user_idx = self.user_index.get(uid, self.unknown_user)

        attribute_candidates = _recommend_by_attributes(
            self.user_attributes.get(uid, {}),
            self.attribute_popularity,
            seen_movie_ids,
            max(topn * 4, 40),
        )

        age_idx, gender_idx, occupation_idx = self._attr_indices(uid)

        if len(seen_indices) >= self.num_items:
            return _pad_with_popular_recommendations(
                attribute_candidates, self.global_popularity, seen_movie_ids, topn
            )[:topn]

        if seen_indices:
            mask = torch.ones(self.num_items, dtype=torch.bool, device=self.device)
            indices_tensor = torch.tensor(
                sorted(seen_indices), device=self.device, dtype=torch.long
            )
            mask[indices_tensor] = False
            candidate_items = self.all_items[mask]
        else:
            candidate_items = self.all_items

        if candidate_items.numel() == 0:
            return _pad_with_popular_recommendations(
                attribute_candidates, self.global_popularity, seen_movie_ids, topn
            )[:topn]

        scores: List[torch.Tensor] = []
        item_batches: List[torch.Tensor] = []
        
        # Inference
        with torch.no_grad():
            for start in range(0, candidate_items.shape[0], self.batch_size):
                batch_items = candidate_items[start : start + self.batch_size]
                batch_size = batch_items.shape[0]
                user_tensor = torch.full(
                    (batch_size,), user_idx, dtype=torch.long, device=self.device
                )
                age_tensor = torch.full(
                    (batch_size,), age_idx, dtype=torch.long, device=self.device
                )
                gender_tensor = torch.full(
                    (batch_size,), gender_idx, dtype=torch.long, device=self.device
                )
                occ_tensor = torch.full(
                    (batch_size,), occupation_idx, dtype=torch.long, device=self.device
                )
                feat_tensor = self.item_features[batch_items]

                preds = model(
                    user_tensor,
                    batch_items,
                    age_tensor,
                    gender_tensor,
                    occ_tensor,
                    feat_tensor,
                )
                scores.append(preds.detach().cpu())
                item_batches.append(batch_items.detach().cpu())

        score_vec = torch.cat(scores).numpy()
        candidate_idx = torch.cat(item_batches).numpy()
        position_lookup = {int(idx): pos for pos, idx in enumerate(candidate_idx)}

        if attribute_candidates:
            for rank, movie_id in enumerate(attribute_candidates):
                idx = self.item_index.get(movie_id)
                if idx is None or idx in seen_indices:
                    continue
                pos = position_lookup.get(int(idx))
                if pos is None:
                    continue
                score_vec[pos] += self.attribute_boost / (rank + 1.0)

        order = np.argsort(-score_vec)
        recommendations: List[str] = []
        blocked = set(seen_movie_ids)
        for pos in order:
            item_idx = int(candidate_idx[pos])
            movie_id = self.index_item.get(item_idx)
            if not movie_id or movie_id in blocked:
                continue
            recommendations.append(movie_id)
            if len(recommendations) >= topn:
                break

        if len(recommendations) < topn and attribute_candidates:
            blocked.update(recommendations)
            for movie_id in attribute_candidates:
                if movie_id in blocked:
                    continue
                recommendations.append(movie_id)
                blocked.add(movie_id)
                if len(recommendations) >= topn:
                    break

        recommendations = _pad_with_popular_recommendations(
            recommendations, self.global_popularity, blocked, topn
        )
        return recommendations[:topn]


# Global recommender instance
_recommender_instance = None


def recommend_for_user(uid: int, topn: int = 20, artifacts: Dict = None) -> List[str]:
    """
    Recommend movies for a given user ID using precomputed artifacts.
    """
    global _recommender_instance
    
    if artifacts is None:
        artifacts = get_artifacts()

    if not artifacts:
        return []

    # Check if it's the new Dual Model artifact
    if "warm_model" in artifacts and "cold_model" in artifacts:
        if _recommender_instance is None:
             _recommender_instance = DualModelRecommender(artifacts)
        return _recommender_instance.recommend(uid, topn)
    
    # Fallback to Legacy Logic (M1/M2 CF)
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
