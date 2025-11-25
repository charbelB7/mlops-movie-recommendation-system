from typing import Dict, List, Set, Tuple, Any
import math
import logging

try:
    from .artifact import get_artifacts
    from .ml_model import DualModel
except ImportError:  # pragma: no cover - fallback when running as script
    from artifact import get_artifacts
    from ml_model import DualModel

import torch
import numpy as np

# Global cache for the loaded model
LOADED_MODEL = None
DEVICE = "cpu"

def _get_or_load_model(artifacts: Dict[str, Any]) -> DualModel | None:
    global LOADED_MODEL, DEVICE
    if LOADED_MODEL is not None:
        return LOADED_MODEL

    state_dict = artifacts.get("model_state_dict")
    config = artifacts.get("model_config")
    
    if not state_dict or not config:
        return None

    try:
        # Determine device
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        model = DualModel(**config)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        LOADED_MODEL = model
        return model
    except Exception as e:
        logging.error(f"Failed to load ML model: {e}")
        return None

def _pad_with_popular_recommendations(
    seed: List[str],
    global_popularity: List[str],
    exclude_ids: Set[str],
    target: int
) -> List[str]:
    """
    Pad a recommendation list if it does not already reach the target length.
    The remaining slots are filled with globally popular items.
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
    Recommend movies for a given user ID using the DualModel (Cold/Warm).
    """
    if artifacts is None:
        artifacts = get_artifacts()

    if not artifacts:
        return []

    # Extract necessary data from artifacts
    indices = artifacts.get("indices", {})
    user_map = indices.get("user", {})
    item_map = indices.get("item", {})
    age_map = indices.get("age", {})
    gender_map = indices.get("gender", {})
    occupation_map = indices.get("occupation", {})
    
    index_item = artifacts.get("index_item", {})
    global_pop = artifacts.get("global_popularity", [])
    user_attrs = artifacts.get("user_attributes", {})
    item_features = artifacts.get("item_features") # numpy array
    
    user_histories = artifacts.get("user_histories", {})
    hist = user_histories.get(uid, {})
    seen_indices = set(hist.keys())
    seen_movie_ids = {
        index_item[idx] for idx in seen_indices if idx in index_item
    }

    # Load Model
    model = _get_or_load_model(artifacts)
    if model is None:
        # Fallback if model loading fails
        return _pad_with_popular_recommendations([], global_pop, seen_movie_ids, topn)

    # Prepare Inputs
    # 1. User Index
    u_idx = user_map.get(uid, indices.get("unknown_user", 0))
    is_cold = (u_idx == 0) or (len(hist) < 3) # Treat as cold if unknown or very little history

    # 2. Attributes
    attrs = user_attrs.get(uid, {})
    age_val = age_map.get(attrs.get("age_bucket", "unknown"), indices.get("unknown_age", 0))
    gender_val = gender_map.get(attrs.get("gender", "unknown"), indices.get("unknown_gender", 0))
    occ_val = occupation_map.get(attrs.get("occupation", "unknown"), indices.get("unknown_occupation", 0))

    # 3. Item Indices (All items)
    # We want to score ALL items to find top K.
    # In a real production system, we'd use an ANN index (Faiss/ScaNN).
    # Here, N_items is small enough (~few thousands?) to score all.
    # If N is large, this will be slow.
    num_items = len(item_map)
    all_item_indices = torch.arange(num_items, device=DEVICE, dtype=torch.long)
    
    # Create tensors for user/attributes (broadcasted)
    age_tensor = torch.full((num_items,), age_val, device=DEVICE, dtype=torch.long)
    gender_tensor = torch.full((num_items,), gender_val, device=DEVICE, dtype=torch.long)
    occ_tensor = torch.full((num_items,), occ_val, device=DEVICE, dtype=torch.long)
    
    item_feats_tensor = None
    if item_features is not None:
        item_feats_tensor = torch.from_numpy(item_features).to(DEVICE)
        # item_features should be (num_items, feat_dim)
        # Ensure it matches all_item_indices length
        if item_feats_tensor.shape[0] != num_items:
             # Mismatch? Fallback or slice. 
             # Usually item_features is aligned with item_map indices 0..N-1
             pass

    # Inference
    with torch.no_grad():
        scores = model.recommend(
            user_idx=u_idx,
            item_idx=all_item_indices,
            age_idx=age_tensor,
            gender_idx=gender_tensor,
            occupation_idx=occ_tensor,
            item_features=item_feats_tensor,
            is_cold=is_cold
        )
    
    # Filter seen items
    # We can set scores of seen items to -inf
    if seen_indices:
        # Convert seen_indices to tensor if needed, or just mask
        # Since we are on GPU/Tensor, let's use scatter or simple indexing if possible
        # But seen_indices is a set of python ints.
        seen_tensor = torch.tensor(list(seen_indices), device=DEVICE, dtype=torch.long)
        # Clamp to valid range just in case
        seen_tensor = seen_tensor[seen_tensor < num_items]
        scores[seen_tensor] = float('-inf')

    # Top K
    # torch.topk is faster than sorting
    k = min(topn, num_items)
    top_scores, top_indices = torch.topk(scores, k)
    
    top_indices_cpu = top_indices.cpu().numpy()
    
    recommendations = []
    for idx in top_indices_cpu:
        item_id = index_item.get(idx)
        if item_id:
            recommendations.append(item_id)
            
    # Pad if needed (e.g. if we filtered too many)
    return _pad_with_popular_recommendations(recommendations, global_pop, seen_movie_ids, topn)
