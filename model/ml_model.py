"""Model definitions for the Milestone 2 machine learning recommender."""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn


class HybridRecModel(nn.Module):
    """Hybrid recommender that blends ID embeddings with demographic and item features."""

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

        if num_users <= 0 or num_items <= 0:
            raise ValueError("num_users and num_items must be positive")

        self.embedding_dim = embedding_dim
        self.attribute_dim = attribute_dim
        self.item_feature_dim = item_feature_dim
        self.item_feature_proj_dim = (
            item_feature_proj_dim
            if item_feature_dim > 0 and item_feature_proj_dim > 0
            else 0
        )

        # ID embeddings (index 0 reserved for unknown/padding)
        self.user_embedding = nn.Embedding(num_users, embedding_dim, padding_idx=0)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.age_embedding = nn.Embedding(num_age_buckets, attribute_dim, padding_idx=0)
        self.gender_embedding = nn.Embedding(
            num_gender_buckets, attribute_dim, padding_idx=0
        )
        self.occupation_embedding = nn.Embedding(
            num_occupation_buckets, attribute_dim, padding_idx=0
        )

        # Optional projection for dense item features (genres, metadata, etc.)
        if self.item_feature_proj_dim:
            self.item_feature_projector = nn.Sequential(
                nn.Linear(item_feature_dim, self.item_feature_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.item_feature_projector = None

        # MLP to combine factors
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
        """Forward pass that returns a relevance score for each user-item pair."""

        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        age_vec = self.age_embedding(age_idx)
        gender_vec = self.gender_embedding(gender_idx)
        occupation_vec = self.occupation_embedding(occupation_idx)

        attr_vec = torch.cat((age_vec, gender_vec, occupation_vec), dim=-1)

        projected_feats: torch.Tensor | None = None
        if self.item_feature_projector is not None:
            if item_features is None:
                raise ValueError(
                    "item_features tensor is required when item feature projection is enabled"
                )
            projected_feats = self.item_feature_projector(item_features)

        components: list[torch.Tensor] = [user_vec, item_vec, attr_vec]
        if projected_feats is not None:
            components.append(projected_feats)
        # Element-wise interaction encourages alignment between user and item IDs.
        components.append(user_vec * item_vec)

        combined = torch.cat(components, dim=-1)
        hidden = self.mlp(combined)
        scores = self.output(hidden).squeeze(-1)
        return scores

    def encode_user(
        self,
        user_idx: torch.Tensor,
        age_idx: torch.Tensor,
        gender_idx: torch.Tensor,
        occupation_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Return the latent representation of a user including demographic embeddings."""

        user_vec = self.user_embedding(user_idx)
        age_vec = self.age_embedding(age_idx)
        gender_vec = self.gender_embedding(gender_idx)
        occupation_vec = self.occupation_embedding(occupation_idx)
        return torch.cat((user_vec, age_vec, gender_vec, occupation_vec), dim=-1)

    def encode_item(
        self,
        item_idx: torch.Tensor,
        item_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the latent representation of an item including projected features."""

        item_vec = self.item_embedding(item_idx)
        if self.item_feature_projector is None:
            return item_vec
        if item_features is None:
            raise ValueError(
                "item_features tensor is required when item feature projection is enabled"
            )
        projected = self.item_feature_projector(item_features)
        return torch.cat((item_vec, projected), dim=-1)

    def named_parameters_requires_grad(self) -> Iterable[tuple[str, nn.Parameter]]:
        """Helper that yields parameters which require gradients. Useful for schedulers."""

        for name, param in self.named_parameters():
            if param.requires_grad:
                yield name, param
