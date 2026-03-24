import torch
import torch.nn as nn
import torch.nn.functional as F


class MLDM(nn.Module):
    """Multi-Layer Dueling Module for cross-modal RGB + point cloud fusion.

    Each ResNet layer is processed into a global descriptor. Point cloud global
    features participate in the weight computation (dueling mechanism) so that
    the two modalities compete and complement each other when determining
    layer importance.

    Args:
        resnet_channels: list of channel counts for each ResNet stage.
        pc_feat_dim: point cloud per-seed-point feature dimension.
        rgb_feat_dim: intermediate RGB feature dimension per layer.
        d_model: output fused feature dimension (rgb_feat_dim + pc_feat_dim).
    """

    def __init__(self, resnet_channels, pc_feat_dim, rgb_feat_dim=256, d_model=512):
        super().__init__()
        self.num_layers = len(resnet_channels)
        self.rgb_feat_dim = rgb_feat_dim

        # Per-layer processors: Conv1x1 + BN + ReLU + GlobalAvgPool
        self.layer_processors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, rgb_feat_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(rgb_feat_dim),
                    nn.ReLU(inplace=True),
                )
                for ch in resnet_channels
            ]
        )

        # Project point cloud global feature for cross-modal weight computation
        self.pc_proj = nn.Sequential(
            nn.Linear(pc_feat_dim, rgb_feat_dim),
            nn.ReLU(inplace=True),
        )

        # Cross-modal weight MLP: concat(all_layer_feats, pc_global) -> weights
        self.weight_mlp = nn.Sequential(
            nn.Linear(rgb_feat_dim * self.num_layers + rgb_feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_layers),
        )

        # Fusion projection: concat(rgb_global, pc_per_point) -> d_model
        self.fusion_proj = nn.Sequential(
            nn.Linear(rgb_feat_dim + pc_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, rgb_features, pc_per_point):
        """
        Args:
            rgb_features: list of tensors from ResNet stages.
            pc_per_point: (B, S, C_pc) per-seed-point features from PointNet++.
        Returns:
            fused: (B, S, d_model) fused multi-modal features.
        """
        B, S, _ = pc_per_point.shape

        # Process each RGB layer to a global descriptor
        layer_feats = []
        for proc, feat in zip(self.layer_processors, rgb_features):
            processed = proc(feat)  # (B, rgb_feat_dim, H, W)
            pooled = F.adaptive_avg_pool2d(processed, 1).flatten(1)  # (B, rgb_feat_dim)
            layer_feats.append(pooled)

        layer_stack = torch.stack(layer_feats, dim=1)  # (B, L, rgb_feat_dim)

        # Cross-modal weight computation (dueling: PC participates)
        pc_global = pc_per_point.max(dim=1)[0]  # (B, C_pc)
        pc_global_proj = self.pc_proj(pc_global)  # (B, rgb_feat_dim)

        rgb_concat = torch.cat(layer_feats, dim=-1)  # (B, L * rgb_feat_dim)
        weight_input = torch.cat([rgb_concat, pc_global_proj], dim=-1)
        weights = F.softmax(self.weight_mlp(weight_input), dim=-1)  # (B, L)

        # Weighted sum of RGB layer descriptors
        rgb_global = (layer_stack * weights.unsqueeze(-1)).sum(dim=1)  # (B, rgb_feat_dim)

        # Expand RGB global to each seed point and fuse with PC features
        rgb_expanded = rgb_global.unsqueeze(1).expand(-1, S, -1)  # (B, S, rgb_feat_dim)
        fused = torch.cat([rgb_expanded, pc_per_point], dim=-1)  # (B, S, rgb+pc)

        return self.fusion_proj(fused)  # (B, S, d_model)
