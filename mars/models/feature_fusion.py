import torch
import torch.nn as nn


class FeatureFusionBlock(nn.Module):
    """Transformer encoder fusion block with a learnable CLS token.

    Processes seed-point features (128 tokens) + 1 CLS token through
    a Transformer encoder for global and per-point feature extraction.
    """

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_layers=6,
        dim_feedforward=None,
        dropout=0.1,
    ):
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.LayerNorm(d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, point_features, seed_xyz=None):
        """
        Args:
            point_features: (B, S, d_model) seed-point features.
            seed_xyz: optional (B, S, 3) seed-point coordinates for positional encoding.
        Returns:
            cls_feature: (B, d_model) global feature.
            point_features: (B, S, d_model) per-point features.
        """
        if seed_xyz is not None:
            point_features = point_features + self.pos_proj(seed_xyz)

        batch_size = point_features.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, point_features], dim=1)  # (B, S+1, d_model)

        tokens = self.encoder(tokens)
        tokens = self.norm(tokens)

        cls_feature = tokens[:, 0, :]
        point_features = tokens[:, 1:, :]
        return cls_feature, point_features
