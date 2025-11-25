"""Model definitions for the Milestone 2 machine learning recommender."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import torch
from torch import nn


class ColdStartModel(nn.Module):
    """
    Cold-start recommender that uses ONLY demographic and item features.
    It does NOT use user ID or item ID embeddings (except for item bias if desired, but strictly speaking cold start implies no ID knowledge).
    However, for 'cold user' but 'warm item', we CAN use item embeddings.
    The requirement says "specialize in cold users".
    So we will use Item Embeddings (assuming items are known) + User Attributes.
    We will NOT use User Embeddings.
    """

    def __init__(
        self,
        *,
        num_items: int,
        num_age_buckets: int,
        num_gender_buckets: int,
        num_occupation_buckets: int,
        embedding_dim: int = 64,
        attribute_dim: int = 16,
        hidden_dims: Sequence[int] | None = (128, 64),
        dropout: float = 0.1,
        item_feature_dim: int = 0,
        item_feature_proj_dim: int = 64,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.attribute_dim = attribute_dim

        # Item embedding (we assume items are generally known, or we use a fallback)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # User Attribute Embeddings
        self.age_embedding = nn.Embedding(num_age_buckets, attribute_dim, padding_idx=0)
        self.gender_embedding = nn.Embedding(
            num_gender_buckets, attribute_dim, padding_idx=0
        )
        self.occupation_embedding = nn.Embedding(
            num_occupation_buckets, attribute_dim, padding_idx=0
        )

        # Optional projection for dense item features
        if item_feature_dim > 0 and item_feature_proj_dim > 0:
            self.item_feature_projector = nn.Sequential(
                nn.Linear(item_feature_dim, item_feature_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.item_feature_proj_dim = item_feature_proj_dim
        else:
            self.item_feature_projector = None
            self.item_feature_proj_dim = 0

        # MLP to combine factors
        # Input: ItemEmb + AgeEmb + GenderEmb + OccEmb + (ItemProj)
        mlp_input_dim = embedding_dim + (attribute_dim * 3)
        if self.item_feature_proj_dim:
            mlp_input_dim += self.item_feature_proj_dim

        hidden_dims = list(hidden_dims or [])
        layers: list[nn.Module] = []
        prev_dim = mlp_input_dim
        for hidden in hidden_dims:
            if hidden <= 0:
                continue
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.output = nn.Linear(prev_dim, 1)

    def forward(
        self,
        item_idx: torch.Tensor,
        age_idx: torch.Tensor,
        gender_idx: torch.Tensor,
        occupation_idx: torch.Tensor,
        item_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        item_vec = self.item_embedding(item_idx)
        age_vec = self.age_embedding(age_idx)
        gender_vec = self.gender_embedding(gender_idx)
        occupation_vec = self.occupation_embedding(occupation_idx)

        components = [item_vec, age_vec, gender_vec, occupation_vec]

        if self.item_feature_projector is not None:
            if item_features is None:
                raise ValueError("item_features required")
            projected_feats = self.item_feature_projector(item_features)
            components.append(projected_feats)

        combined = torch.cat(components, dim=-1)
        hidden = self.mlp(combined)
        scores = self.output(hidden).squeeze(-1)
        return scores


class WarmStartModel(nn.Module):
    """
    Warm-start recommender that uses User ID embeddings + Attributes + Item Embeddings + Features.
    This is essentially the original HybridRecModel.
    """

    def __init__(
        self,
        *,
        num_users: int,
        num_items: int,
        num_age_buckets: int,
        num_gender_buckets: int,
        num_occupation_buckets: int,
        embedding_dim: int = 64,
        attribute_dim: int = 16,
        hidden_dims: Sequence[int] | None = (128, 64),
        dropout: float = 0.1,
        item_feature_dim: int = 0,
        item_feature_proj_dim: int = 64,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.attribute_dim = attribute_dim

        self.user_embedding = nn.Embedding(num_users, embedding_dim, padding_idx=0)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.age_embedding = nn.Embedding(num_age_buckets, attribute_dim, padding_idx=0)
        self.gender_embedding = nn.Embedding(
            num_gender_buckets, attribute_dim, padding_idx=0
        )
        self.occupation_embedding = nn.Embedding(
            num_occupation_buckets, attribute_dim, padding_idx=0
        )

        if item_feature_dim > 0 and item_feature_proj_dim > 0:
            self.item_feature_projector = nn.Sequential(
                nn.Linear(item_feature_dim, item_feature_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.item_feature_proj_dim = item_feature_proj_dim
        else:
            self.item_feature_projector = None
            self.item_feature_proj_dim = 0

        # MLP Input: UserEmb + ItemEmb + AgeEmb + GenderEmb + OccEmb + (ItemProj) + (User*Item Interaction)
        # Note: Original model had User*Item interaction. We keep it.
        mlp_input_dim = (embedding_dim * 3) + (attribute_dim * 3)
        if self.item_feature_proj_dim:
            mlp_input_dim += self.item_feature_proj_dim

        hidden_dims = list(hidden_dims or [])
        layers: list[nn.Module] = []
        prev_dim = mlp_input_dim
        for hidden in hidden_dims:
            if hidden <= 0:
                continue
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.output = nn.Linear(prev_dim, 1)

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        age_idx: torch.Tensor,
        gender_idx: torch.Tensor,
        occupation_idx: torch.Tensor,
        item_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        age_vec = self.age_embedding(age_idx)
        gender_vec = self.gender_embedding(gender_idx)
        occupation_vec = self.occupation_embedding(occupation_idx)

        components = [user_vec, item_vec, age_vec, gender_vec, occupation_vec]

        if self.item_feature_projector is not None:
            if item_features is None:
                raise ValueError("item_features required")
            projected_feats = self.item_feature_projector(item_features)
            components.append(projected_feats)

        # Interaction term
        components.append(user_vec * item_vec)

        combined = torch.cat(components, dim=-1)
        hidden = self.mlp(combined)
        scores = self.output(hidden).squeeze(-1)
        return scores


class DualModel(nn.Module):
    """
    Wrapper that contains both Cold and Warm models and routes based on user status.
    """

    def __init__(
        self,
        *,
        num_users: int,
        num_items: int,
        num_age_buckets: int,
        num_gender_buckets: int,
        num_occupation_buckets: int,
        embedding_dim: int = 64,
        attribute_dim: int = 16,
        hidden_dims: Sequence[int] | None = (128, 64),
        dropout: float = 0.1,
        item_feature_dim: int = 0,
        item_feature_proj_dim: int = 64,
    ) -> None:
        super().__init__()
        self.cold_model = ColdStartModel(
            num_items=num_items,
            num_age_buckets=num_age_buckets,
            num_gender_buckets=num_gender_buckets,
            num_occupation_buckets=num_occupation_buckets,
            embedding_dim=embedding_dim,
            attribute_dim=attribute_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            item_feature_dim=item_feature_dim,
            item_feature_proj_dim=item_feature_proj_dim,
        )

        self.warm_model = WarmStartModel(
            num_users=num_users,
            num_items=num_items,
            num_age_buckets=num_age_buckets,
            num_gender_buckets=num_gender_buckets,
            num_occupation_buckets=num_occupation_buckets,
            embedding_dim=embedding_dim,
            attribute_dim=attribute_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            item_feature_dim=item_feature_dim,
            item_feature_proj_dim=item_feature_proj_dim,
        )

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        age_idx: torch.Tensor,
        gender_idx: torch.Tensor,
        occupation_idx: torch.Tensor,
        item_features: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns a tuple of (cold_scores, warm_scores).
        We compute BOTH so we can train both simultaneously or mix them.
        """
        cold_scores = self.cold_model(
            item_idx, age_idx, gender_idx, occupation_idx, item_features
        )
        warm_scores = self.warm_model(
            user_idx, item_idx, age_idx, gender_idx, occupation_idx, item_features
        )
        return cold_scores, warm_scores

    def recommend(
        self,
        user_idx: int,
        item_idx: torch.Tensor,
        age_idx: torch.Tensor,
        gender_idx: torch.Tensor,
        occupation_idx: torch.Tensor,
        item_features: torch.Tensor | None = None,
        is_cold: bool = False,
    ) -> torch.Tensor:
        """
        Inference method that routes to the appropriate model.
        """
        if is_cold or user_idx == 0:
            return self.cold_model(
                item_idx, age_idx, gender_idx, occupation_idx, item_features
            )
        else:
            # For warm model, we need to expand user_idx to match item_idx batch size
            user_tensor = torch.full_like(item_idx, user_idx)
            return self.warm_model(
                user_tensor,
                item_idx,
                age_idx,
                gender_idx,
                occupation_idx,
                item_features,
            )

    def named_parameters_requires_grad(self) -> Iterable[tuple[str, nn.Parameter]]:
        for name, param in self.named_parameters():
            if param.requires_grad:
                yield name, param
