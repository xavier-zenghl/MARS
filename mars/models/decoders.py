import torch
import torch.nn as nn
import torch.nn.functional as F


class MovabilityDecoder(nn.Module):
    """Per-point binary movability prediction."""

    def __init__(self, in_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, point_features):
        """Return movability logits with shape (B, S, 1)."""
        return self.mlp(point_features)


class VotingModule(nn.Module):
    """Per-seed-point voting for joint parameters.

    Each seed point independently votes for the joint axis position,
    direction, and state. Final predictions are the mean of all votes.
    No hard thresholding is used, avoiding gradient issues during training.
    """

    def __init__(self, in_dim=512, hidden_dim=256):
        super().__init__()
        # Feature offset for better aggregation
        self.feat_offset = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_dim),
        )
        # Per-seed-point vote heads
        self.vote_h = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )
        self.vote_u = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )
        self.vote_v = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, seed_xyz, seed_features):
        """
        Args:
            seed_xyz: (B, S, 3) seed point coordinates.
            seed_features: (B, S, C) seed point features.
        Returns:
            h: (B, 3) joint axis position (mean of per-point votes).
            u: (B, 3) joint axis direction (normalized mean vote).
            v: (B, 1) joint state.
            agg_features: (B, C) aggregated features for downstream.
        """
        # Feature offset
        offsets = self.feat_offset(seed_features)
        voted_features = seed_features + offsets  # (B, S, C)

        # Each seed point votes for joint parameters
        h_offsets = self.vote_h(voted_features)  # (B, S, 3)
        h_votes = seed_xyz + h_offsets  # offset from seed positions
        u_votes = self.vote_u(voted_features)  # (B, S, 3)
        v_votes = self.vote_v(voted_features)  # (B, S, 1)

        # Average all votes
        h = h_votes.mean(dim=1)  # (B, 3)
        u = F.normalize(u_votes.mean(dim=1), dim=-1)  # (B, 3)
        v = v_votes.mean(dim=1)  # (B, 1)

        # Aggregated features for type classification
        agg_features = voted_features.mean(dim=1)  # (B, C)

        return h, u, v, agg_features


class JointTypeDecoder(nn.Module):
    """Binary joint type classifier: revolute vs prismatic."""

    def __init__(self, in_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def forward(self, aggregated_features):
        return self.mlp(aggregated_features)


class PerceptionScoreDecoder(nn.Module):
    """Predict perception quality score in [0, 1]."""

    def __init__(self, in_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, cls_feature):
        return self.mlp(cls_feature)
