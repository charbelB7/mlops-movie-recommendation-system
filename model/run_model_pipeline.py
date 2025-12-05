"""Train Milestone models and evaluate them across user cohorts."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from train_models import (
    DEFAULT_ML_BATCH_SIZE,
    DEFAULT_ML_EPOCHS,
    DEFAULT_ML_LR,
    DEFAULT_ML_NEGATIVES,
    train_all,
)

from ml_model import HybridRecModel

SELF_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SELF_DIR / '.data'
DEFAULT_ARTIFACTS_DIR = SELF_DIR / '.artifacts'
DEFAULT_EVALUATION_DIR = SELF_DIR / '.evaluation'

DEFAULT_TEST_DATA = DEFAULT_DATA_DIR / "Test" / "clean_data.parquet"
K_VALUES = [5, 10, 20]
MAX_K = max(K_VALUES)
LOW_HISTORY_THRESHOLD = 3
ATTRIBUTE_BOOST_CF = 0.3
ATTRIBUTE_BOOST_LIMIT = 8
ATTRIBUTE_FILL_LIMIT = 4
COLD_USER_ATTR_RATIO = 0.4
ATTRIBUTE_BOOST_ML = 0.25
RESULTS_FILENAME = "comparison_segmented.json"

USER_COL = "user_id"
ITEM_COL = "movie_id"
RATING_COL = "rating"
MINUTES_COL = "minutes_watched"


def load_artifact(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def ensure_dataset(path: Path) -> Path:
    if path.exists():
        return path
    alt = path.with_suffix(".csv")
    if alt.exists():
        return alt
    # Fallback to checking if it exists in model/data directly if Test/ is missing
    if "Test" in str(path):
        fallback = path.parent.parent / path.name
        if fallback.exists():
            return fallback
        fallback_csv = fallback.with_suffix(".csv")
        if fallback_csv.exists():
            return fallback_csv
    raise FileNotFoundError(f"Dataset not found: {path}")


def load_test_interactions(min_positive: int = 1) -> Dict[int, Set[str]]:
    test_path = ensure_dataset(DEFAULT_TEST_DATA)
    df = (
        pd.read_parquet(test_path)
        if test_path.suffix == ".parquet"
        else pd.read_csv(test_path)
    )

    df = df.copy()
    df["relevant"] = False

    if RATING_COL in df.columns:
        df.loc[df[RATING_COL] >= 3, "relevant"] = True
        df.loc[df[RATING_COL] < 2, "relevant"] = False

    if MINUTES_COL in df.columns:
        threshold_col = df.get("runtime")
        if threshold_col is not None:
            df["watch_threshold"] = threshold_col * 0.5
            df.loc[df["watch_threshold"].isna(), "watch_threshold"] = 20.0
        else:
            df["watch_threshold"] = 20.0
        watched_enough = df[MINUTES_COL] >= df["watch_threshold"]
        if RATING_COL in df.columns:
            no_negative = df[RATING_COL].isna() | (df[RATING_COL] >= 3)
        else:
            no_negative = True
        df.loc[watched_enough & no_negative, "relevant"] = True

    relevant = df[df["relevant"]]
    interactions: Dict[int, Set[str]] = defaultdict(set)
    for _, row in relevant.iterrows():
        interactions[int(row[USER_COL])].add(str(row[ITEM_COL]))

    return {
        uid: items for uid, items in interactions.items() if len(items) >= min_positive
    }


def precision_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    if k == 0:
        return 0.0
    recs = recommended[:k]
    if not recs:
        return 0.0
    hits = sum(1 for item in recs if item in relevant)
    return hits / float(k)


def recall_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    recs = recommended[:k]
    hits = sum(1 for item in recs if item in relevant)
    return hits / float(len(relevant))


def ndcg_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    recs = recommended[:k]
    dcg = 0.0
    for idx, item in enumerate(recs):
        if item in relevant:
            dcg += 1.0 / np.log2(idx + 2)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def attribute_personalized_candidates(
    uid: int,
    attribute_popularity: Dict[str, Dict[str, List[str]]],
    user_attributes: Dict[int, Dict[str, str]],
    exclude_ids: Set[str],
    max_items: int,
) -> List[str]:
    attrs = user_attributes.get(uid, {})
    scored: Dict[str, float] = {}
    priorities = (("age_bucket", 1.0), ("gender", 0.75), ("occupation", 0.5))

    for attr_name, weight in priorities:
        buckets = attribute_popularity.get(attr_name, {})
        attr_value = attrs.get(attr_name)
        candidates = []
        if attr_value:
            candidates.append(attr_value)
        if "unknown" in buckets:
            candidates.append("unknown")
        for candidate in candidates:
            movies = buckets.get(candidate, [])
            for rank, movie_id in enumerate(movies):
                if movie_id in exclude_ids:
                    continue
                score = weight / (rank + 1.0)
                if score > scored.get(movie_id, 0.0):
                    scored[movie_id] = score

    ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
    return [movie for movie, _ in ranked[:max_items]]


def pad_with_popularity(
    seed: List[str], global_popularity: List[str], exclude_ids: Set[str], target: int
) -> List[str]:
    out = list(seed)
    blocked = set(seed) | exclude_ids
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
        return global_popularity[:topn]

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


def recommend_m1(uid: int, topn: int, artifacts: Dict[str, Any]) -> List[str]:
    item_index: Dict[str, int] = artifacts.get("item_index", {})
    index_item: Dict[int, str] = artifacts.get("index_item", {})
    sim_topk: Dict[int, List[Tuple[int, float]]] = artifacts.get("sim_topK", {})
    global_pop = artifacts.get("global_popularity", [])
    histories: Dict[int, Dict[int, float]] = artifacts.get("user_histories", {})

    hist = histories.get(uid, {})
    if not hist:
        return global_pop[:topn]

    seen = set(hist.keys())
    scores: Dict[int, float] = {}
    for item_idx, weight in hist.items():
        for neighbor, sim_score in sim_topk.get(item_idx, []):
            if neighbor in seen:
                continue
            scores[neighbor] = scores.get(neighbor, 0.0) + sim_score * weight

    if not scores:
        pop = [movie for movie in global_pop if item_index.get(movie) not in seen]
        return pop[:topn]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out: List[str] = [index_item[i] for i, _ in ranked[:topn] if i in index_item]

    if len(out) < topn:
        blocked = set(out) | {index_item[i] for i in seen if i in index_item}
        for movie in global_pop:
            if movie not in blocked:
                out.append(movie)
            if len(out) >= topn:
                break
    return out[:topn]


def recommend_m2_cf(uid: int, topn: int, artifacts: Dict[str, Any]) -> List[str]:
    item_index: Dict[str, int] = artifacts.get("item_index", {})
    index_item: Dict[int, str] = artifacts.get("index_item", {})
    sim_topk: Dict[int, List[Tuple[int, float]]] = artifacts.get("sim_topK", {})
    global_pop = artifacts.get("global_popularity", [])
    histories: Dict[int, Dict[int, float]] = artifacts.get("user_histories", {})
    user_attrs: Dict[int, Dict[str, str]] = artifacts.get("user_attributes", {})
    attribute_pop = artifacts.get("attribute_popularity", {})

    hist = histories.get(uid, {})
    seen = set(hist.keys())
    seen_ids = {index_item[i] for i in seen if i in index_item}

    attribute_candidates = attribute_personalized_candidates(
        uid, attribute_pop, user_attrs, seen_ids, max(topn * 3, 20)
    )

    if not hist:
        return blend_cold_start_candidates(
            attribute_candidates, global_pop, seen_ids, topn
        )

    scores: Dict[int, float] = {}
    for item_idx, weight in hist.items():
        for neighbor, sim_score in sim_topk.get(item_idx, []):
            if neighbor in seen:
                continue
            scores[neighbor] = scores.get(neighbor, 0.0) + sim_score * weight

    if len(hist) < LOW_HISTORY_THRESHOLD and attribute_candidates:
        for rank, movie_id in enumerate(attribute_candidates[:ATTRIBUTE_BOOST_LIMIT]):
            idx = item_index.get(movie_id)
            if idx is None or idx in seen:
                continue
            boost = ATTRIBUTE_BOOST_CF / math.log2(rank + 2.0)
            scores[idx] = scores.get(idx, 0.0) + boost

    if not scores:
        blended = pad_with_popularity(attribute_candidates, global_pop, seen_ids, topn)
        return blended[:topn]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out: List[str] = [index_item[i] for i, _ in ranked[:topn] if i in index_item]

    if len(out) < topn and attribute_candidates:
        blocked = set(out) | seen_ids
        added = 0
        for movie in attribute_candidates:
            if movie not in blocked:
                out.append(movie)
                blocked.add(movie)
                added += 1
            if len(out) >= topn or added >= ATTRIBUTE_FILL_LIMIT:
                break

    out = pad_with_popularity(out, global_pop, seen_ids, topn)
    return out[:topn]


class DualModelRecommender:
    def __init__(
        self,
        artifacts: Dict[str, Any],
        device: Optional[torch.device] = None,
        batch_size: int = 8192,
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
        
        # For cold model, we must force user_idx to 0 (unknown)
        # For warm model, we use the actual user_idx if available
        if is_cold:
            user_idx = self.unknown_user
        else:
            user_idx = self.user_index.get(uid, self.unknown_user)

        attribute_candidates = attribute_personalized_candidates(
            uid,
            self.attribute_popularity,
            self.user_attributes,
            seen_movie_ids,
            max(topn * 4, 40),
        )

        age_idx, gender_idx, occupation_idx = self._attr_indices(uid)

        if len(seen_indices) >= self.num_items:
            return pad_with_popularity(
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
            return pad_with_popularity(
                attribute_candidates, self.global_popularity, seen_movie_ids, topn
            )[:topn]

        scores: List[torch.Tensor] = []
        item_batches: List[torch.Tensor] = []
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

        recommendations = pad_with_popularity(
            recommendations, self.global_popularity, blocked, topn
        )
        return recommendations[:topn]


def generate_all_recommendations(
    models: List[Tuple[str, Callable[[int, int], List[str]]]],
    users: Set[int],
    k: int,
    verbose: bool = True,
) -> Dict[str, Dict[int, List[str]]]:
    all_recs = defaultdict(dict)
    total_users = len(users)
    for model_name, recommend_fn in models:
        if verbose:
            print(f"  Pre-computing recommendations for {model_name}...")
        for idx, uid in enumerate(users, start=1):
            all_recs[model_name][uid] = recommend_fn(uid, k)
            if verbose and idx % 1000 == 0:
                print(f"    Progress: {idx}/{total_users} users")
    return all_recs


def evaluate_model(
    model_name: str,
    recommendations: Dict[int, List[str]],
    interactions: Dict[int, Set[str]],
    k_values: Sequence[int],
    verbose: bool = True,
) -> Dict[str, Any]:
    metrics_by_k = {k: defaultdict(list) for k in k_values}

    if verbose:
        print(f"  Evaluating {model_name} on {len(interactions)} users")

    for idx, (uid, relevant) in enumerate(interactions.items(), start=1):
        recs = recommendations.get(uid, [])
        for k in k_values:
            metrics_by_k[k]["precision"].append(precision_at_k(recs, relevant, k))
            metrics_by_k[k]["recall"].append(recall_at_k(recs, relevant, k))
            metrics_by_k[k]["ndcg"].append(ndcg_at_k(recs, relevant, k))

    aggregated = {
        "metrics": {
            f"@{k}": {
                "precision": (
                    float(np.mean(metrics_by_k[k]["precision"]))
                    if metrics_by_k[k]["precision"]
                    else 0.0
                ),
                "recall": (
                    float(np.mean(metrics_by_k[k]["recall"]))
                    if metrics_by_k[k]["recall"]
                    else 0.0
                ),
                "ndcg": (
                    float(np.mean(metrics_by_k[k]["ndcg"]))
                    if metrics_by_k[k]["ndcg"]
                    else 0.0
                ),
            }
            for k in k_values
        }
    }
    return aggregated


def evaluate_segments(
    precomputed_recs: Dict[str, Dict[int, List[str]]],
    segments: Dict[str, Dict[int, Set[str]]],
    k_values: Sequence[int],
    verbose: bool = True,
) -> Dict[str, Any]:
    segment_results: Dict[str, Any] = {}

    for segment_name, interactions in segments.items():
        summary = {
            "num_users": len(interactions),
            "num_interactions": int(sum(len(items) for items in interactions.values())),
            "models": {},
        }

        if verbose:
            print(
                f"\n{'-' * 60}\nSegment: {segment_name} (users={summary['num_users']})\n{'-' * 60}"
            )

        if not interactions:
            if verbose:
                print("  No users found for this segment; skipping evaluation.")
            segment_results[segment_name] = summary
            continue

        for model_name, recs in precomputed_recs.items():
            summary["models"][model_name] = evaluate_model(
                model_name, recs, interactions, k_values, verbose=verbose
            )
        segment_results[segment_name] = summary
    return segment_results


def compute_improvements(
    segment_results: Dict[str, Any],
    reference_model: str,
    target_model: str,
) -> Dict[str, Any]:
    improvements: Dict[str, Any] = {}
    for segment, data in segment_results.items():
        models = data.get("models", {})
        ref = models.get(reference_model)
        target = models.get(target_model)
        if not ref or not target:
            continue
        improvements[segment] = {}
        for k in K_VALUES:
            key = f"@{k}"
            ref_metrics = ref["metrics"].get(key, {})
            tgt_metrics = target["metrics"].get(key, {})
            improvements[segment][key] = {
                metric: tgt_metrics.get(metric, 0.0) - ref_metrics.get(metric, 0.0)
                for metric in ("precision", "recall", "ndcg")
            }
    return improvements


def find_recent_artifacts(name_prefix: str, count: int, output_dir: Path) -> List[Path]:
    """Find the most recent artifacts matching the prefix."""
    files = list(output_dir.glob(f"{name_prefix}_*.pkl.gz"))
    # Sort by modification time (or filename if timestamp is in name)
    # Since we use ISO-like timestamp in filename, sorting by name works
    files.sort(key=lambda p: p.name, reverse=True)
    return files[:count]


def run_pipeline(
    *,
    skip_train: bool = False,
    only_train: bool = False,
    evaluate_segments_flag: bool = True,
    output_dir: Path | None = None,
    verbose: bool = True,
    ml_epochs: int = DEFAULT_ML_EPOCHS,
    ml_batch_size: int = DEFAULT_ML_BATCH_SIZE,
    ml_lr: float = DEFAULT_ML_LR,
    ml_negatives: int = DEFAULT_ML_NEGATIVES,
) -> Dict[str, Any]:
    out_dir = output_dir or DEFAULT_EVALUATION_DIR

    # Always prepare data (fetch from S3 and split) to ensure freshness
    # even if we are skipping training.
    from train_models import prepare_data
    prepare_data()

    if not skip_train:
        train_all(
            output_dir=DEFAULT_ARTIFACTS_DIR,
            skip_m1=True, # Assuming we don't need to retrain M1 every time
            skip_m2_cf=True, # Assuming we don't need to retrain M2 CF every time
            skip_m2_dual=False,
            ml_epochs=ml_epochs,
            ml_batch_size=ml_batch_size,
            ml_lr=ml_lr,
            ml_negatives=ml_negatives,
        )
        
    if only_train:
        if verbose:
            print("Training complete. Exiting as --only-train was specified.")
        return {}

    if verbose:
        print("\nLoading artifacts...")
    
    # Find latest M1 and M2_CF (assuming they exist or were trained previously)
    m1_files = find_recent_artifacts("milestone1_cf", 1, DEFAULT_ARTIFACTS_DIR)
    m2_cf_files = find_recent_artifacts("milestone2_cf", 1, DEFAULT_ARTIFACTS_DIR)
    
    m1_artifacts = load_artifact(m1_files[0]) if m1_files else {}
    m2_cf_artifacts = load_artifact(m2_cf_files[0]) if m2_cf_files else {}

    # Find last 3 Dual Model artifacts
    dual_files = find_recent_artifacts("milestone2_dual", 3, DEFAULT_ARTIFACTS_DIR)
    
    if not dual_files:
        print("No Dual Model artifacts found. Please run training.")
        return {}

    test_interactions = load_test_interactions(min_positive=1)

    segments: Dict[str, Dict[int, Set[str]]]
    if evaluate_segments_flag:
        # Use the first dual artifact to determine warm/cold split for evaluation consistency
        ref_artifacts = load_artifact(dual_files[0])
        warm_user_ids = set(
            int(uid) for uid in ref_artifacts.get("user_histories", {}).keys()
        )
        cold_interactions = {
            uid: items
            for uid, items in test_interactions.items()
            if uid not in warm_user_ids
        }
        warm_interactions = {
            uid: items
            for uid, items in test_interactions.items()
            if uid in warm_user_ids
        }
        segments = {
            "cold_users": cold_interactions,
            "warm_users": warm_interactions,
            "mixed_users": test_interactions,
        }

        # Fairness / Demographic Segments
        user_attrs = ref_artifacts.get("user_attributes", {})
        
        # 1. Gender Segments
        gender_segments = defaultdict(dict)
        for uid, items in test_interactions.items():
            attrs = user_attrs.get(uid, {})
            gender = attrs.get("gender", "unknown")
            gender_segments[f"gender_{gender}"][uid] = items
        segments.update(gender_segments)

        # 2. Age Segments
        age_segments = defaultdict(dict)
        for uid, items in test_interactions.items():
            attrs = user_attrs.get(uid, {})
            age = attrs.get("age_bucket", "unknown")
            age_segments[f"age_{age}"][uid] = items
        segments.update(age_segments)

        # 3. Occupation Segments (Top 5 most common to avoid clutter)
        occupation_counts = defaultdict(int)
        for uid in test_interactions:
            attrs = user_attrs.get(uid, {})
            occupation_counts[attrs.get("occupation", "unknown")] += 1
        
        top_occupations = sorted(occupation_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_occ_keys = {k for k, _ in top_occupations}

        occupation_segments = defaultdict(dict)
        for uid, items in test_interactions.items():
            attrs = user_attrs.get(uid, {})
            occ = attrs.get("occupation", "unknown")
            if occ in top_occ_keys:
                occupation_segments[f"occupation_{occ}"][uid] = items
        segments.update(occupation_segments)

    else:
        segments = {"all_users": test_interactions}

    models = []
    if m1_artifacts:
        models.append(("milestone1_cf", lambda uid, topn: recommend_m1(uid, topn, m1_artifacts)))
    if m2_cf_artifacts:
        models.append(("milestone2_cf", lambda uid, topn: recommend_m2_cf(uid, topn, m2_cf_artifacts)))

    # Add last 3 dual models
    # Add last 3 dual models
    for i, path in enumerate(dual_files):
        artifacts = load_artifact(path)
        recommender = DualModelRecommender(artifacts)
        name = f"dual_model_v{i+1}" # v1 is latest
        models.append((name, recommender.recommend))

    if verbose:
        print("\nPre-computing recommendations for all users...")
    
    all_test_users = set(test_interactions.keys())
    precomputed_recs = generate_all_recommendations(
        models, all_test_users, MAX_K, verbose=verbose
    )

    segment_results = evaluate_segments(precomputed_recs, segments, K_VALUES, verbose=verbose)
    
    # Compute improvements of latest dual model vs CF
    improvements_vs_cf = {}
    if m2_cf_artifacts and dual_files:
        improvements_vs_cf = compute_improvements(
            segment_results, "milestone2_cf", "dual_model_v1"
        )

    results_payload = {
        "timestamp": datetime.now().isoformat(),
        "k_values": K_VALUES,
        "segments": segment_results,
        "improvements_vs_cf": improvements_vs_cf,
        "artifacts": {
            "m1": str(m1_files[0]) if m1_files else None,
            "m2_cf": str(m2_cf_files[0]) if m2_cf_files else None,
            "dual_models": [str(p) for p in dual_files]
        },
    }

    results_path = out_dir / RESULTS_FILENAME
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)

    if verbose:
        print(f"\nResults saved to {results_path}")
        for segment, data in segment_results.items():
            models_data = data.get("models", {})
            if not models_data:
                continue
            print(f"\nSegment summary: {segment}")
            for model_name, metrics in models_data.items():
                metric_str = ", ".join(
                    f"{key}: P={vals['precision']:.4f}, R={vals['recall']:.4f}, NDCG={vals['ndcg']:.4f}"
                    for key, vals in metrics.get("metrics", {}).items()
                )
                print(f"  {model_name}: {metric_str}")

    return results_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train milestone models and evaluate their recommendation quality"
    )
    parser.add_argument(
        "--only-train",
        action="store_true",
        help="Run training only and exit without evaluation.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and only run evaluation.",
    )
    parser.add_argument(
        "--no-segments",
        action="store_true",
        help="Evaluate all test users as a single cohort only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
        help="Directory for storing artifacts and evaluation results",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output",
    )
    parser.add_argument(
        "--ml-epochs",
        type=int,
        default=DEFAULT_ML_EPOCHS,
        help="Epochs for ML model training",
    )
    parser.add_argument(
        "--ml-batch-size",
        type=int,
        default=DEFAULT_ML_BATCH_SIZE,
        help="Batch size for ML model training",
    )
    parser.add_argument(
        "--ml-lr",
        type=float,
        default=DEFAULT_ML_LR,
        help="Learning rate for ML model training",
    )
    parser.add_argument(
        "--ml-negatives",
        type=int,
        default=DEFAULT_ML_NEGATIVES,
        help="Sampled negatives per positive interaction for ML training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        skip_train=args.skip_train,
        only_train=args.only_train,
        evaluate_segments_flag=not args.no_segments,
        output_dir=args.output_dir,
        verbose=not args.quiet,
        ml_epochs=args.ml_epochs,
        ml_batch_size=args.ml_batch_size,
        ml_lr=args.ml_lr,
        ml_negatives=args.ml_negatives,
    )


if __name__ == "__main__":
    main()
