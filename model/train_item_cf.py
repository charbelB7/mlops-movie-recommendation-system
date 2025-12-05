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
        "user_attributes": dict[user_id -> {"age_bucket": str, "gender": str, "occupation": str}],
        "attribute_popularity": dict[attr -> dict[value -> list[movie_id]]],
        "artifact_metadata": {...},
    }
"""

from __future__ import annotations
import argparse, os, gzip, pickle
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
# from cloud_storage import upload_to_model

RATING_COL = "rating"
MINUTES_COL = "minutes_watched"
USER_COL = "user_id"
ITEM_COL = "movie_id"
ATTR_TOPK = 200
ATTR_MIN_INTERACTIONS = 3


def slugify_tag(value: object) -> str:
    """
    Normalize attribute values so they can be used as dictionary keys.
    """
    if value is None:
        return "unknown"
    if pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    if text in ("", "nan", "none"):
        return "unknown"
    cleaned = []
    for ch in text:
        if ch.isalnum():
            cleaned.append(ch)
        else:
            cleaned.append("_")
    slug = "".join(cleaned).strip("_")
    return slug or "unknown"


def bucket_age(value: object) -> str:
    """
    Bucketize age into coarse groups to mitigate sparsity.
    """
    if value is None or pd.isna(value):
        return "unknown"
    try:
        age = int(float(value))
    except (TypeError, ValueError):
        return "unknown"
    if age < 10:
        return "under_10"
    if age >= 70:
        return "70_plus"
    decade = (age // 10) * 10
    return f"{decade}s"


def truthy(value: object) -> bool:
    """
    Convert different representations of booleans to Python bool.
    """
    if isinstance(value, str):
        candidate = value.strip().lower()
        if candidate in ("true", "1", "yes", "y", "t"):
            return True
        if candidate in ("false", "0", "no", "n", "f", ""):
            return False
    return bool(value)


def _resolve_column(frame: pd.DataFrame, target: str) -> Optional[str]:
    target_lower = target.lower()
    for col in frame.columns:
        if col.lower() == target_lower:
            return col
    return None


def extract_user_attributes(
    df: pd.DataFrame, supplemental_df: Optional[pd.DataFrame] = None
) -> Dict[int, Dict[str, str]]:
    """
    Build a mapping from user_id -> attribute tags used for personalization.

    Args:
        df: Primary dataframe (typically the training interactions frame).
        supplemental_df: Optional dataframe that contains demographic attributes for
            users that might not be present in the training split (e.g., full user
            directory).
    Returns:
        Dict[int, Dict[str, str]]: user_id -> {age_bucket, gender, occupation}
    """

    user_attrs: Dict[int, Dict[str, str]] = {}

    def normalize_value(value: object) -> str:
        if value is None:
            return "unknown"
        if pd.isna(value):
            return "unknown"
        return slugify_tag(value)

    def merge_attrs(uid: int, new_attrs: Dict[str, str]) -> None:
        existing = user_attrs.get(uid)
        if existing is None:
            user_attrs[uid] = new_attrs
            return
        for key, value in new_attrs.items():
            if not value or value == "unknown":
                continue
            if existing.get(key) in (None, "unknown"):
                existing[key] = value
        user_attrs[uid] = existing

    def process_frame(frame: pd.DataFrame) -> None:
        if frame is None or frame.empty:
            return
        if USER_COL not in frame.columns:
            return

        gender_cols = [c for c in frame.columns if c.lower().startswith("gender_")]
        occupation_cols = [
            c for c in frame.columns if c.lower().startswith("occupation_")
        ]

        gender_value_col = _resolve_column(frame, "gender")
        occupation_value_col = _resolve_column(frame, "occupation")
        age_col = _resolve_column(frame, "age")

        subset_cols = {USER_COL}
        if age_col:
            subset_cols.add(age_col)
        subset_cols.update(gender_cols)
        subset_cols.update(occupation_cols)
        if gender_value_col:
            subset_cols.add(gender_value_col)
        if occupation_value_col:
            subset_cols.add(occupation_value_col)

        user_frame = frame[list(subset_cols)].drop_duplicates([USER_COL]).copy()
        user_frame[USER_COL] = pd.to_numeric(user_frame[USER_COL], errors="coerce")
        user_frame = user_frame.dropna(subset=[USER_COL])

        for _, row in user_frame.iterrows():
            try:
                uid = int(row[USER_COL])
            except (TypeError, ValueError):
                continue

            age_bucket = "unknown"
            if age_col and age_col in row:
                age_bucket = normalize_value(bucket_age(row.get(age_col)))

            gender = "unknown"
            for col in gender_cols:
                val = row.get(col)
                if pd.isna(val):
                    continue
                if truthy(val):
                    gender = normalize_value(col.replace("gender_", ""))
                    break
            if gender == "unknown" and gender_value_col:
                gender = normalize_value(row.get(gender_value_col))

            occupation = "unknown"
            for col in occupation_cols:
                val = row.get(col)
                if pd.isna(val):
                    continue
                if truthy(val):
                    occupation = normalize_value(col.replace("occupation_", ""))
                    break
            if occupation == "unknown" and occupation_value_col:
                occupation = normalize_value(row.get(occupation_value_col))

            merge_attrs(
                uid,
                {
                    "age_bucket": age_bucket,
                    "gender": gender,
                    "occupation": occupation,
                },
            )

    process_frame(df)
    process_frame(supplemental_df)

    return user_attrs


def compute_attribute_popularity(
    ratings: pd.DataFrame, user_attrs: Dict[int, Dict[str, str]], top_k: int = ATTR_TOPK
) -> Dict[str, Dict[str, List[str]]]:
    """
    Aggregate per-attribute popularity lists that can be used for cold-start personalization.
    """
    if not user_attrs or ratings.empty:
        return {"age_bucket": {}, "gender": {}, "occupation": {}}

    attr_records = [{"user_id": uid, **attrs} for uid, attrs in user_attrs.items()]
    attr_df = pd.DataFrame(attr_records)

    merged = ratings.merge(attr_df, on=USER_COL, how="left")
    attribute_popularity: Dict[str, Dict[str, List[str]]] = {}

    for attr in ("age_bucket", "gender", "occupation"):
        subset = merged.dropna(subset=[attr])
        if subset.empty:
            attribute_popularity[attr] = {}
            continue

        agg = (
            subset.groupby([attr, ITEM_COL])
            .agg(
                score_sum=("score", "sum"),
                interactions=("score", "count"),
            )
            .reset_index()
        )

        buckets: Dict[str, List[str]] = {}
        for attr_value, group in agg.groupby(attr):
            filtered = group[group["interactions"] >= ATTR_MIN_INTERACTIONS]
            if filtered.empty:
                continue
            ordered = filtered.sort_values(
                ["score_sum", "interactions"], ascending=[False, False]
            )
            top_movies = ordered[ITEM_COL].astype(str).head(top_k).tolist()
            buckets[str(attr_value)] = top_movies
        attribute_popularity[attr] = buckets

    return attribute_popularity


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


def load_user_attribute_frame(path: str) -> pd.DataFrame:
    """Load a supplemental user attribute dataframe if available."""

    if not path:
        return pd.DataFrame()

    if not os.path.exists(path):
        raise FileNotFoundError(f"Supplemental user attribute file not found: {path}")

    if path.endswith(".parquet"):
        return pd.read_parquet(path)

    return pd.read_csv(path)


def build_training_frames(
    df: pd.DataFrame, meta_exclude: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Use only necessary columns
    # Make sure rating_filled exists
    cols_to_use = [USER_COL, ITEM_COL]
    if MINUTES_COL in df.columns:
        cols_to_use.append(MINUTES_COL)
    else:
        # If minutes_watched is missing, we can't do much if rating is also missing
        # But let's assume at least one exists or we handle it later
        pass
        
    if RATING_COL in df.columns:
        cols_to_use.append(RATING_COL)
    
    ratings = df[cols_to_use].copy()
    
    if RATING_COL not in ratings.columns:
        ratings[RATING_COL] = np.nan
        
    if MINUTES_COL not in ratings.columns:
        ratings[MINUTES_COL] = np.nan
    ratings[USER_COL] = ratings[USER_COL].astype(int, errors="ignore")
    ratings[ITEM_COL] = ratings[ITEM_COL].astype(str)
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
    ap.add_argument(
        "--all-users",
        type=str,
        default=None,
        help=(
            "Optional path to CSV/Parquet containing demographics for all users. "
            "When omitted, the script attempts to use data/user_data.(parquet|csv)."
        ),
    )
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, ".data")

    # Determine clean_data path: prefer parquet if available
    if args.clean is None:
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

    supplemental_df = None
    user_attr_path = args.all_users
    if user_attr_path is None:
        candidates = [
            os.path.join(data_dir, "user_data.parquet"),
            os.path.join(data_dir, "user_data.csv"),
        ]
        user_attr_path = next((p for p in candidates if os.path.exists(p)), None)

    if user_attr_path:
        try:
            supplemental_df = load_user_attribute_frame(user_attr_path)
            print(
                f"Loaded supplemental user attributes from {user_attr_path} "
                f"(rows={len(supplemental_df)})"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load supplemental user data from {user_attr_path}: {exc}"
            ) from exc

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
    user_attrs = extract_user_attributes(df, supplemental_df)
    attribute_popularity = compute_attribute_popularity(ratings, user_attrs)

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
    global_pop = [str(m) for m in grp[ITEM_COL].tolist()]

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

    metadata = {
        "model_version": "hybrid-ibcf-v2",
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        + "Z",
        "training_params": {
            "K": int(args.k),
            "alpha": alpha,
            "supplemental_user_source": user_attr_path,
        },
        "attribute_topk": ATTR_TOPK,
        "users_profiled": len(user_attrs),
        "items_indexed": len(item_to_idx),
    }

    artifacts = {
        "item_index": item_to_idx,
        "index_item": {i: m for m, i in item_to_idx.items()},
        "sim_topK": topK,
        "K": int(args.k),
        "alpha": alpha,
        "global_popularity": global_pop,
        "user_histories": user_hist,
        "user_attributes": user_attrs,
        "attribute_popularity": attribute_popularity,
        "artifact_metadata": metadata,
    }

    out_path = args.out
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb") as f:
        pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"Saved artifacts to {out_path}. Items: {len(item_to_idx)}, Users with history: {len(user_hist)}"
    )
    # Upload the artifact to the cloud storage
    # upload_to_model(out_path, os.path.basename(out_path))
    print(f"Uploaded artifact to the cloud storage")


if __name__ == "__main__":
    main()
