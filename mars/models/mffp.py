import torch.nn as nn

from mars.models.decoders import (
    JointTypeDecoder,
    MovabilityDecoder,
    PerceptionScoreDecoder,
    VotingModule,
)
from mars.models.feature_fusion import FeatureFusionBlock
from mars.models.mldm import MLDM
from mars.models.pointnet2_backbone import PointNet2Backbone
from mars.models.resnet_backbone import ResNetBackbone


class MFFP(nn.Module):
    """Multimodal Feature Fusion Perception model.

    Architecture:
        1. ResNet18 extracts multi-layer RGB features
        2. PointNet++ extracts 128 seed points with per-point features
        3. MLDM fuses RGB + PC via cross-modal dueling
        4. Transformer encoder refines fused features (129 tokens)
        5. Decoders predict movability, joint type, joint params, perception score
    """

    RESNET_CHANNELS = [64, 64, 128, 256, 512]

    def __init__(self, cfg):
        super().__init__()
        d_model = cfg["d_model"]
        pc_feat_dim = cfg.get("pc_feat_dim", 256)
        num_seed_points = cfg.get("num_seed_points", 128)

        self.resnet = ResNetBackbone(pretrained=cfg.get("resnet_pretrained", True))
        self.pointnet2 = PointNet2Backbone(
            in_channels=0,
            out_channels=pc_feat_dim,
            num_seed_points=num_seed_points,
        )
        self.mldm = MLDM(
            resnet_channels=self.RESNET_CHANNELS,
            pc_feat_dim=pc_feat_dim,
            rgb_feat_dim=256,
            d_model=d_model,
        )
        self.fusion = FeatureFusionBlock(
            d_model=d_model,
            nhead=cfg["nhead"],
            num_layers=cfg["num_transformer_layers"],
        )

        self.mov_decoder = MovabilityDecoder(in_dim=d_model)
        self.sample_mov_decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 4, 1),
        )
        self.voting = VotingModule(in_dim=d_model, hidden_dim=d_model // 2)
        self.type_decoder = JointTypeDecoder(in_dim=d_model)
        self.score_decoder = PerceptionScoreDecoder(in_dim=d_model)

    def forward(self, rgb, points):
        """
        Args:
            rgb: (B, 3, H, W)
            points: (B, N, 3) raw point cloud (N >= 512).
        Returns:
            dict with movability, joint_type, joint_params, perception_score,
            cls_feature, seed_indices.
        """
        rgb_features = self.resnet(rgb)
        seed_xyz, pc_seed_features, seed_indices = self.pointnet2(points)

        fused = self.mldm(rgb_features, pc_seed_features)
        cls_feature, point_features = self.fusion(fused, seed_xyz)

        movability = self.mov_decoder(point_features)  # (B, S, 1)
        sample_movability = self.sample_mov_decoder(fused.mean(dim=1))  # (B, 1)
        h, u, v, agg_features = self.voting(seed_xyz, point_features)
        joint_type = self.type_decoder(agg_features)
        perception_score = self.score_decoder(cls_feature)

        return {
            "movability": movability,
            "sample_movability": sample_movability,
            "joint_type": joint_type,
            "joint_params": {"h": h, "u": u, "v": v},
            "perception_score": perception_score,
            "cls_feature": cls_feature,
            "seed_indices": seed_indices,
        }
