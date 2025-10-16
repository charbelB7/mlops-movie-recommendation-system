"""
Item-based Collaborative Filtering training*

- Reads milestone1/model/data/clean_data.(csv|parquet)
- Uses user-item interactions from `rating` (explicit) or `minutes_watched` (implicit) to build item vectors.
- Builds a hybrid item–item similarity matrix that combines:
    * Collaborative similarity (cosine over user-rating vectors)
    * Content similarity (cosine over movie metadata columns from the merged dataset)
- Saves artifacts (gzip pickle) for inference:
    {
        "item_index": {movie_id -> idx},
        "index_item": {idx -> movie_id},
        "sim_topK": dict[int, list[tuple[int, float]]],  # topK neighbors per item
        "K": K,
        "alpha": alpha,
        "global_popularity": [movie_id1, movie_id2, ...],
        "user_histories": dict[user_id -> dict[movie_idx -> score]],
    }
"""

from __future__ import annotations
import argparse, os, gzip, pickle
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

RATING_COL = "rating"
MINUTES_COL = "minutes_watched"
USER_COL = "user_id"
ITEM_COL = "movie_id"


# Heuristic to map minutes watched to a pseudo-rating if explicit rating is missing
def derive_rating(minutes: float) -> float:
    if pd.isna(minutes):
        return np.nan
    # cap at 120 min, scale to 1..5, minimum 1 if watched > 0
    cap = 120.0
    x = max(0.0, min(cap, float(minutes)))
    if x == 0.0:
        return np.nan
    return 1.0 + 4.0 * (x / cap)


def build_training_frames(
    df: pd.DataFrame, meta_exclude: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Use only necessary columns
    # Make sure rating_filled exists
    ratings = df[[USER_COL, ITEM_COL, RATING_COL, MINUTES_COL]].copy()
    # derive score
    scores = ratings[RATING_COL].astype(float)
    missing = scores.isna()
    scores.loc[missing] = ratings.loc[missing, MINUTES_COL].map(derive_rating)
    ratings["score"] = scores
    ratings = ratings.dropna(subset=["score"])
    # Keep the latest interaction per user-item if duplicates (by timestamp if available)
    if "timestamp" in df.columns:
        # use timestamp to pick the most recent score
        tmp = df[[USER_COL, ITEM_COL, "timestamp"]].copy()
        tmp["ts"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
        ratings = ratings.merge(
            tmp[[USER_COL, ITEM_COL, "ts"]], on=[USER_COL, ITEM_COL], how="left"
        )
        ratings = ratings.sort_values(["user_id", "movie_id", "ts"]).drop_duplicates(
            [USER_COL, ITEM_COL], keep="last"
        )
        ratings = ratings.drop(columns=["ts"])
    else:
        ratings = ratings.drop_duplicates([USER_COL, ITEM_COL], keep="last")

    # Construct user-item sparse matrix
    users = ratings[USER_COL].astype(int).astype("category")
    items = ratings[ITEM_COL].astype(str).astype("category")
    user_index = users.cat.codes.values
    item_index = items.cat.codes.values
    user_cats = list(users.cat.categories)
    item_cats = list(items.cat.categories)
    ratings["score"] = ratings["score"].astype(float)
    ui_matrix = sparse.csr_matrix(
        (ratings["score"].values, (user_index, item_index)),
        shape=(len(user_cats), len(item_cats)),
    )

    # Item-content matrix from metadata columns (binary/one-hot + numeric)
    # Take the first row per item (metadata duplicated across users)
    meta_cols = [c for c in df.columns if c not in meta_exclude]
    meta = df.drop_duplicates([ITEM_COL])[[ITEM_COL] + meta_cols].copy()
    meta = meta.set_index(ITEM_COL).reindex(item_cats)  # align to item order
    # Fill NaNs: numeric -> 0, boolean -> 0, object -> 0
    for c in meta.columns:
        if pd.api.types.is_numeric_dtype(meta[c]):
            meta[c] = meta[c].fillna(0.0)
        else:
            # convert to category/boolish then to numeric 0/1 for content similarity
            meta[c] = (
                meta[c]
                .astype(str)
                .fillna("")
                .astype("category")
                .cat.codes.replace(-1, 0)
            )

    meta_matrix = sparse.csr_matrix(meta.values.astype(float))

    return ratings, ui_matrix, meta_matrix, user_cats, item_cats, meta


def topk_sim(sim_dense: np.ndarray, K: int) -> Dict[int, List[Tuple[int, float]]]:
    n = sim_dense.shape[0]
    out: Dict[int, List[Tuple[int, float]]] = {}
    for i in range(n):
        row = sim_dense[i].copy()
        row[i] = -np.inf  # exclude self
        if K < n - 1:
            idx = np.argpartition(-row, K)[:K]
        else:
            idx = np.arange(n)
        # sort those
        sub = sorted(
            [(j, float(row[j])) for j in idx if np.isfinite(row[j]) and row[j] > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        out[i] = sub[:K]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--clean",
        type=str,
        required=False,
        default=None,
        help="Path to clean_data csv or parquet",
    )
    ap.add_argument("--out", type=str, required=True, help="Output artifact .pkl.gz")
    ap.add_argument("--k", type=int, default=100, help="top K neighbors per item")
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.7,
        help="weight for collaborative similarity; (1-alpha) for content",
    )
    args = ap.parse_args()

    # Determine clean_data path: prefer parquet if available
    if args.clean is None:
        # default relative to this file
        here = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(here, "data")
        candidates = [
            os.path.join(data_dir, "clean_data.parquet"),
            os.path.join(data_dir, "clean_data.csv"),
        ]
        clean_path = next((p for p in candidates if os.path.exists(p)), None)
        if clean_path is None:
            raise FileNotFoundError(
                "clean_data.(csv|parquet) not found. Please place it in milestone1/model/data/"
            )
    else:
        clean_path = args.clean

    # Load clean_data
    if clean_path.endswith(".parquet"):
        try:
            df = pd.read_parquet(clean_path)
        except Exception:
            df = pd.read_csv(clean_path.replace(".parquet", ".csv"))
    else:
        df = pd.read_csv(clean_path)

    # Columns to exclude from metadata matrix (identifiers and interaction fields)
    meta_exclude = [
        USER_COL,
        ITEM_COL,
        RATING_COL,
        MINUTES_COL,
        "timestamp",
        "id",
        "tmdb_id",
        "title",
        "original_title",
        "homepage",
        # interaction-derived columns if present
        "score",
    ]

    ratings, ui_matrix, meta_matrix, user_cats, item_cats, meta = build_training_frames(
        df, meta_exclude
    )

    # Compute collaborative cosine
    cf_sim = cosine_similarity(ui_matrix.T)  # item x item

    # Content similarity
    content_sim = cosine_similarity(meta_matrix)

    # Hybrid
    alpha = float(args.alpha)
    sim = alpha * cf_sim + (1.0 - alpha) * content_sim

    # Keep Top-K neighbors per item
    topK = topk_sim(sim, args.k)

    # Popularity fallback: rank items by (#unique_users, total_minutes, avg_rating)
    grp = (
        ratings.groupby(ITEM_COL)
        .agg(
            users=("user_id", "nunique"),
            minutes=("score", "sum"),
            avg=("score", "mean"),
        )
        .reset_index()
    )
    grp = grp.sort_values(["users", "minutes", "avg"], ascending=[False, False, False])
    global_pop = grp[ITEM_COL].tolist()

    # User histories mapping (for fast inference)
    user_hist = {}
    # map item cat to index
    item_to_idx = {m: i for i, m in enumerate(item_cats)}
    for uid, sub in ratings.groupby(USER_COL):
        d = {}
        for _, r in sub.iterrows():
            j = item_to_idx.get(str(r[ITEM_COL]))
            if j is not None:
                d[j] = float(r["score"])
        user_hist[int(uid)] = d

    artifacts = {
        "item_index": item_to_idx,
        "index_item": {i: m for m, i in item_to_idx.items()},
        "sim_topK": topK,
        "K": int(args.k),
        "alpha": alpha,
        "global_popularity": global_pop,
        "user_histories": user_hist,
    }

    out_path = args.out
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb") as f:
        pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"Saved artifacts to {out_path}. Items: {len(item_to_idx)}, Users with history: {len(user_hist)}"
    )


if __name__ == "__main__":
    main()
