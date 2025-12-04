"""Train the Dual-Model Recommender (Cold + Warm)."""

from __future__ import annotations

import argparse
import gzip
import os
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

import train_item_cf as cf_utils
from ml_model import HybridRecModel

USER_COL = cf_utils.USER_COL
ITEM_COL = cf_utils.ITEM_COL
RATING_COL = cf_utils.RATING_COL
MINUTES_COL = cf_utils.MINUTES_COL


@dataclass
class IndexMaps:
    user: Dict[int, int]
    item: Dict[str, int]
    age: Dict[str, int]
    gender: Dict[str, int]
    occupation: Dict[str, int]
    unknown_user: int
    unknown_age: int
    unknown_gender: int
    unknown_occupation: int


class InteractionDataset(Dataset):
    def __init__(
        self,
        user_indices: List[int],
        item_indices: List[int],
        age_indices: List[int],
        gender_indices: List[int],
        occupation_indices: List[int],
        targets: List[float],
        force_cold: bool = False,
    ) -> None:
        if not user_indices:
            raise ValueError("Dataset cannot be empty")
        
        self.user_idx = torch.tensor(user_indices, dtype=torch.long)
        if force_cold:
            # Map all users to 0 (unknown/padding) to simulate cold start
            self.user_idx = torch.zeros_like(self.user_idx)
            
        self.item_idx = torch.tensor(item_indices, dtype=torch.long)
        self.age_idx = torch.tensor(age_indices, dtype=torch.long)
        self.gender_idx = torch.tensor(gender_indices, dtype=torch.long)
        self.occupation_idx = torch.tensor(occupation_indices, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return self.targets.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            self.user_idx[idx],
            self.item_idx[idx],
            self.age_idx[idx],
            self.gender_idx[idx],
            self.occupation_idx[idx],
            self.targets[idx],
        )


def build_category_index(values: Iterable[str]) -> Dict[str, int]:
    normalized = {str(v) if v is not None else "unknown" for v in values}
    normalized.discard("None")
    normalized.discard("nan")
    normalized.discard("NaN")
    ordered = sorted(v for v in normalized if v != "unknown")
    vocab = {"unknown": 0}
    for idx, value in enumerate(ordered, start=1):
        vocab[value] = idx
    return vocab


def build_index_maps(
    ratings: pd.DataFrame,
    user_attrs: Dict[int, Dict[str, str]],
    item_labels: List[str],
) -> IndexMaps:
    user_ids = sorted(
        {int(uid) for uid in ratings[USER_COL].astype(int).unique().tolist()}
    )
    user_map = {
        uid: idx + 1 for idx, uid in enumerate(user_ids)
    }  # reserve 0 for unknown
    item_map = {item_id: idx for idx, item_id in enumerate(item_labels)}

    age_values = [attrs.get("age_bucket", "unknown") for attrs in user_attrs.values()]
    gender_values = [attrs.get("gender", "unknown") for attrs in user_attrs.values()]
    occupation_values = [
        attrs.get("occupation", "unknown") for attrs in user_attrs.values()
    ]

    age_map = build_category_index(age_values)
    gender_map = build_category_index(gender_values)
    occupation_map = build_category_index(occupation_values)

    return IndexMaps(
        user=user_map,
        item=item_map,
        age=age_map,
        gender=gender_map,
        occupation=occupation_map,
        unknown_user=0,
        unknown_age=age_map.get("unknown", 0),
        unknown_gender=gender_map.get("unknown", 0),
        unknown_occupation=occupation_map.get("unknown", 0),
    )


def build_attr_index_lookup(
    user_attrs: Dict[int, Dict[str, str]],
    indices: IndexMaps,
) -> Tuple[Dict[int, Tuple[int, int, int]], Tuple[int, int, int]]:
    default_tuple = (
        indices.unknown_age,
        indices.unknown_gender,
        indices.unknown_occupation,
    )
    lookup: Dict[int, Tuple[int, int, int]] = {}
    for uid, attrs in user_attrs.items():
        age = indices.age.get(attrs.get("age_bucket", "unknown"), indices.unknown_age)
        gender = indices.gender.get(
            attrs.get("gender", "unknown"), indices.unknown_gender
        )
        occupation = indices.occupation.get(
            attrs.get("occupation", "unknown"), indices.unknown_occupation
        )
        lookup[int(uid)] = (age, gender, occupation)
    return lookup, default_tuple


def add_negative_samples(
    ratings: pd.DataFrame,
    item_labels: List[str],
    negatives_per_positive: int,
    seed: int,
) -> pd.DataFrame:
    if negatives_per_positive <= 0:
        return ratings

    rng = np.random.default_rng(seed)
    catalog = [str(item) for item in item_labels]
    user_positive = (
        ratings.groupby(USER_COL)[ITEM_COL]
        .apply(lambda s: {str(item) for item in s.tolist()})
        .to_dict()
    )

    negative_rows: List[Dict[str, object]] = []
    for uid, seen_items in user_positive.items():
        available = [item for item in catalog if item not in seen_items]
        if not available:
            continue
        sample_size = min(len(available), len(seen_items) * negatives_per_positive)
        if sample_size <= 0:
            continue
        sampled = rng.choice(available, size=sample_size, replace=False)
        uid_int = int(uid)
        for item_id in sampled:
            negative_rows.append(
                {
                    USER_COL: uid_int,
                    ITEM_COL: str(item_id),
                    "score": 0.0,
                    "target": 0.0,
                }
            )

    if not negative_rows:
        return ratings

    negatives_df = pd.DataFrame(negative_rows)
    combined = pd.concat([ratings, negatives_df], ignore_index=True, sort=False)
    return combined


def build_dataset(
    frame: pd.DataFrame,
    indices: IndexMaps,
    attr_lookup: Dict[int, Tuple[int, int, int]],
    attr_default: Tuple[int, int, int],
    force_cold: bool = False,
) -> InteractionDataset:
    user_idx: List[int] = []
    item_idx: List[int] = []
    age_idx: List[int] = []
    gender_idx: List[int] = []
    occupation_idx: List[int] = []
    targets: List[float] = []

    for _, row in frame.iterrows():
        try:
            uid = int(row[USER_COL])
        except (TypeError, ValueError):
            continue
        item_id = str(row[ITEM_COL])
        idx = indices.item.get(item_id)
        if idx is None:
            continue
        age_i, gender_i, occ_i = attr_lookup.get(uid, attr_default)
        target_val = row.get("target")
        if pd.isna(target_val):
            continue
        user_idx.append(indices.user.get(uid, indices.unknown_user))
        item_idx.append(idx)
        age_idx.append(age_i)
        gender_idx.append(gender_i)
        occupation_idx.append(occ_i)
        targets.append(float(target_val))

    return InteractionDataset(
        user_idx, item_idx, age_idx, gender_idx, occupation_idx, targets, force_cold=force_cold
    )


def prepare_item_features(
    meta: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = meta.astype(float).values
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std == 0.0] = 1.0
    normalized = (features - mean) / std
    normalized = np.nan_to_num(normalized, copy=False)
    return (
        normalized.astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def parse_hidden_dims(raw: str) -> List[int]:
    if not raw:
        return [128, 64]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    dims = []
    for part in parts:
        try:
            dims.append(int(part))
        except ValueError:
            raise ValueError(f"Invalid hidden dimension: {part}") from None
    return dims or [128, 64]


def train_single_model(
    model_name: str,
    train_dataset: InteractionDataset,
    val_dataset: Optional[InteractionDataset],
    item_feature_tensor: torch.Tensor,
    indices: IndexMaps,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    num_users_override: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    
    print(f"\n--- Training {model_name} Model ---")
    
    num_users = num_users_override if num_users_override is not None else (len(indices.user) + 1)
    num_items = len(indices.item)
    num_age = len(indices.age)
    num_gender = len(indices.gender)
    num_occupation = len(indices.occupation)

    hidden_dims = parse_hidden_dims(args.hidden_dims)

    model = HybridRecModel(
        num_users=num_users,
        num_items=num_items,
        num_age_buckets=num_age,
        num_gender_buckets=num_gender,
        num_occupation_buckets=num_occupation,
        embedding_dim=args.embedding_dim,
        attribute_dim=args.attribute_dim,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
        item_feature_dim=item_feature_tensor.shape[1],
        item_feature_proj_dim=args.item_feature_proj_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=pin_memory,
        )
        if val_dataset is not None
        else None
    )

    history: List[Dict[str, float]] = []
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val = float("inf")
    patience = max(1, int(args.patience)) if val_loader is not None else None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        sample_count = 0
        for batch in train_loader:
            user_idx, item_idx, age_idx, gender_idx, occ_idx, target = batch
            user_idx = user_idx.to(device, non_blocking=pin_memory)
            item_idx = item_idx.to(device, non_blocking=pin_memory)
            age_idx = age_idx.to(device, non_blocking=pin_memory)
            gender_idx = gender_idx.to(device, non_blocking=pin_memory)
            occ_idx = occ_idx.to(device, non_blocking=pin_memory)
            target = target.to(device, non_blocking=pin_memory)
            feats = item_feature_tensor[item_idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                preds = model(user_idx, item_idx, age_idx, gender_idx, occ_idx, feats)
                loss = criterion(preds, target)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            train_loss += float(loss.detach()) * target.size(0)
            sample_count += target.size(0)

        train_loss /= max(sample_count, 1)

        val_loss = float("nan")
        if val_loader is not None:
            model.eval()
            total = 0
            accum = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    user_idx, item_idx, age_idx, gender_idx, occ_idx, target = batch
                    user_idx = user_idx.to(device, non_blocking=pin_memory)
                    item_idx = item_idx.to(device, non_blocking=pin_memory)
                    age_idx = age_idx.to(device, non_blocking=pin_memory)
                    gender_idx = gender_idx.to(device, non_blocking=pin_memory)
                    occ_idx = occ_idx.to(device, non_blocking=pin_memory)
                    target = target.to(device, non_blocking=pin_memory)
                    feats = item_feature_tensor[item_idx]

                    with torch.cuda.amp.autocast(enabled=use_amp):
                        preds = model(
                            user_idx, item_idx, age_idx, gender_idx, occ_idx, feats
                        )
                        loss = criterion(preds, target)
                    accum += float(loss.detach()) * target.size(0)
                    total += target.size(0)
            val_loss = accum / max(total, 1)

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1
                if patience is not None and patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch} (patience={patience})")
                    break
        else:
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": None if np.isnan(val_loss) else val_loss,
            }
        )
        val_msg = f", val_loss={val_loss:.4f}" if val_loader is not None else ""
        print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f}{val_msg}")

    if best_state is None:
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    
    config = {
        "num_users": num_users,
        "num_items": num_items,
        "num_age_buckets": num_age,
        "num_gender_buckets": num_gender,
        "num_occupation_buckets": num_occupation,
        "embedding_dim": args.embedding_dim,
        "attribute_dim": args.attribute_dim,
        "hidden_dims": hidden_dims,
        "dropout": args.dropout,
        "item_feature_dim": int(item_feature_tensor.shape[1]),
        "item_feature_proj_dim": args.item_feature_proj_dim,
    }
    
    return best_state, config


def train(args: argparse.Namespace) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, ".data")

    if args.train is None:
        candidates = [
            os.path.join(data_dir, "Train", "clean_data.parquet"),
            os.path.join(data_dir, "Train", "clean_data.csv"),
        ]
        train_path = next((p for p in candidates if os.path.exists(p)), None)
        if train_path is None:
            raise FileNotFoundError(
                "Training data not found in milestone2/model/data/Train/"
            )
    else:
        train_path = args.train

    if train_path.endswith(".parquet"):
        try:
            df = pd.read_parquet(train_path)
        except Exception:
            df = pd.read_csv(train_path.replace(".parquet", ".csv"))
    else:
        df = pd.read_csv(train_path)

    user_attr_path = args.all_users
    if user_attr_path is None:
        candidates = [
            os.path.join(data_dir, "user_data.parquet"),
            os.path.join(data_dir, "user_data.csv"),
        ]
        user_attr_path = next((p for p in candidates if os.path.exists(p)), None)

    supplemental_df = None
    if user_attr_path:
        supplemental_df = cf_utils.load_user_attribute_frame(user_attr_path)
        print(
            f"Loaded supplemental user attributes from {user_attr_path} (rows={len(supplemental_df)})"
        )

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
        "score",
    ]

    ratings, _, _, _, item_labels, meta = cf_utils.build_training_frames(
        df, meta_exclude
    )
    user_attrs = cf_utils.extract_user_attributes(df, supplemental_df)

    score_min = float(ratings["score"].min())
    score_max = float(ratings["score"].max())
    scale = max(score_max - score_min, 1e-6)
    ratings = ratings.copy()
    ratings["target"] = (ratings["score"] - score_min) / scale
    ratings["target"] = ratings["target"].clip(0.0, 1.0)

    negatives_per_positive = max(0, int(args.negatives_per_positive))
    base_training_frame = ratings[[USER_COL, ITEM_COL, "score", "target"]].copy()
    augmented = add_negative_samples(
        base_training_frame,
        item_labels,
        negatives_per_positive=negatives_per_positive,
        seed=args.seed,
    )

    val_split = max(0.0, min(0.4, float(args.val_split)))
    if val_split > 0 and len(augmented) >= 20:
        stratify_labels = None
        if augmented["target"].nunique() > 1:
            stratify_labels = (augmented["target"] > 0).astype(int)
        train_frame, val_frame = train_test_split(
            augmented,
            test_size=val_split,
            random_state=args.seed,
            shuffle=True,
            stratify=stratify_labels,
        )
    else:
        train_frame = augmented
        val_frame = None

    target_min = float(train_frame["target"].min())
    target_max = float(train_frame["target"].max())

    indices = build_index_maps(ratings, user_attrs, item_labels)
    attr_lookup, attr_default = build_attr_index_lookup(user_attrs, indices)

    item_features, feature_mean, feature_std = prepare_item_features(meta)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    item_feature_tensor = torch.from_numpy(item_features).to(device)

    # --- Train Warm Model ---
    # Uses standard training data
    train_dataset_warm = build_dataset(train_frame, indices, attr_lookup, attr_default, force_cold=False)
    val_dataset_warm = build_dataset(val_frame, indices, attr_lookup, attr_default, force_cold=False) if val_frame is not None else None
    
    warm_state, warm_config = train_single_model(
        "Warm",
        train_dataset_warm,
        val_dataset_warm,
        item_feature_tensor,
        indices,
        args,
        device,
        use_amp
    )

    # --- Train Cold Model ---
    # Uses same data but forces user_idx to 0 to learn only from demographics/items
    train_dataset_cold = build_dataset(train_frame, indices, attr_lookup, attr_default, force_cold=True)
    val_dataset_cold = build_dataset(val_frame, indices, attr_lookup, attr_default, force_cold=True) if val_frame is not None else None

    # For Cold model, we can set num_users=1 since we only use index 0
    cold_state, cold_config = train_single_model(
        "Cold",
        train_dataset_cold,
        val_dataset_cold,
        item_feature_tensor,
        indices,
        args,
        device,
        use_amp,
        num_users_override=1
    )

    # --- Save Artifacts ---
    attribute_popularity = cf_utils.compute_attribute_popularity(ratings, user_attrs)

    popularity_frame = (
        ratings.groupby(ITEM_COL)
        .agg(
            users=(USER_COL, "nunique"),
            score_sum=("score", "sum"),
            avg_score=("score", "mean"),
        )
        .reset_index()
    )
    popularity_frame = popularity_frame.sort_values(
        ["users", "score_sum", "avg_score"], ascending=[False, False, False]
    )
    global_popularity = popularity_frame[ITEM_COL].astype(str).tolist()

    user_histories: Dict[int, Dict[int, float]] = {}
    for uid, group in ratings.groupby(USER_COL):
        hist: Dict[int, float] = {}
        for _, row in group.iterrows():
            item_id = str(row[ITEM_COL])
            item_idx = indices.item.get(item_id)
            if item_idx is None:
                continue
            hist[item_idx] = float(row["score"])
        user_histories[int(uid)] = hist

    artifact_metadata = {
        "model_name": "dual-hybrid-ml-v1",
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat() + "Z",
        "device": str(device),
        "use_amp": use_amp,
        "train_path": train_path,
        "supplemental_user_source": user_attr_path,
        "negatives_per_positive": negatives_per_positive,
        "score_range_raw": {"min": score_min, "max": score_max},
        "target_range": {"min": target_min, "max": target_max},
    }

    artifacts = {
        "warm_model": {
            "state_dict": warm_state,
            "config": warm_config,
        },
        "cold_model": {
            "state_dict": cold_state,
            "config": cold_config,
        },
        "indices": {
            "user": indices.user,
            "item": indices.item,
            "age": indices.age,
            "gender": indices.gender,
            "occupation": indices.occupation,
            "unknown_user": indices.unknown_user,
            "unknown_age": indices.unknown_age,
            "unknown_gender": indices.unknown_gender,
            "unknown_occupation": indices.unknown_occupation,
        },
        "index_item": {idx: item_id for item_id, idx in indices.item.items()},
        "item_features": item_features,
        "item_feature_mean": feature_mean,
        "item_feature_std": feature_std,
        "item_feature_columns": list(meta.columns),
        "score_range": {"min": target_min, "max": target_max},
        "score_range_raw": {"min": score_min, "max": score_max},
        "user_attributes": user_attrs,
        "attribute_popularity": attribute_popularity,
        "global_popularity": global_popularity,
        "user_histories": user_histories,
        "artifact_metadata": artifact_metadata,
        "negatives_per_positive": negatives_per_positive,
    }

    out_path = args.out
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with gzip.open(out_path, "wb") as fh:
        pickle.dump(artifacts, fh, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved Dual-Model artifacts to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Dual-Model Recommender")
    parser.add_argument(
        "--train", type=str, default=None, help="Path to training clean_data file"
    )
    parser.add_argument(
        "--all-users",
        type=str,
        default=None,
        help="Optional path to user attribute CSV/parquet containing all users",
    )
    parser.add_argument(
        "--out", type=str, required=True, help="Output artifact path (.pkl.gz)"
    )
    parser.add_argument(
        "--epochs", type=int, default=12, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=4096, help="Training batch size"
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Weight decay for AdamW",
    )
    parser.add_argument(
        "--embedding-dim", type=int, default=64, help="User/item embedding dimension"
    )
    parser.add_argument(
        "--attribute-dim", type=int, default=16, help="Demographic embedding dimension"
    )
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default="256,128",
        help="Comma separated hidden layer sizes (e.g., '256,128')",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.15, help="Dropout probability"
    )
    parser.add_argument(
        "--item-feature-proj-dim",
        type=int,
        default=64,
        help="Projection dimension for dense item metadata features",
    )
    parser.add_argument(
        "--val-split", type=float, default=0.1, help="Validation split ratio"
    )
    parser.add_argument(
        "--patience", type=int, default=4, help="Early stopping patience (epochs)"
    )
    parser.add_argument(
        "--negatives-per-positive",
        type=int,
        default=4,
        help="Number of sampled negatives per positive interaction",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
