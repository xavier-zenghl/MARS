import pytest
import torch


def test_resnet_backbone_output_shapes():
    from mars.models.resnet_backbone import ResNetBackbone

    model = ResNetBackbone(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    features = model(x)

    assert len(features) == 5, "Should return 5 block features"
    assert features[0].shape[0] == 2
    for feature in features:
        assert feature.dim() == 4


def test_resnet_backbone_feature_channels():
    from mars.models.resnet_backbone import ResNetBackbone

    model = ResNetBackbone(pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    features = model(x)

    expected_channels = [64, 64, 128, 256, 512]
    for feature, channels in zip(features, expected_channels):
        assert feature.shape[1] == channels, (
            f"Expected {channels} channels, got {feature.shape[1]}"
        )


def test_pointnet2_backbone_output_shapes():
    from mars.models.pointnet2_backbone import PointNet2Backbone

    model = PointNet2Backbone(in_channels=0, out_channels=256, num_seed_points=128)
    points = torch.randn(2, 2048, 3)
    seed_xyz, seed_features, seed_indices = model(points)

    assert seed_xyz.shape == (2, 128, 3)
    assert seed_features.shape == (2, 128, 256)
    assert seed_indices.shape == (2, 128)


def test_mldm_output_shape():
    from mars.models.mldm import MLDM

    model = MLDM(
        resnet_channels=[64, 64, 128, 256, 512],
        pc_feat_dim=256,
        rgb_feat_dim=256,
        d_model=512,
    )
    rgb_features = [
        torch.randn(2, 64, 56, 56),
        torch.randn(2, 64, 56, 56),
        torch.randn(2, 128, 28, 28),
        torch.randn(2, 256, 14, 14),
        torch.randn(2, 512, 7, 7),
    ]
    pc_per_point = torch.randn(2, 128, 256)

    fused = model(rgb_features, pc_per_point)
    assert fused.shape == (2, 128, 512)


def test_feature_fusion_block():
    from mars.models.feature_fusion import FeatureFusionBlock

    model = FeatureFusionBlock(d_model=512, nhead=8, num_layers=2)
    per_point_features = torch.randn(2, 128, 512)

    cls_feat, point_feat = model(per_point_features)
    assert cls_feat.shape == (2, 512), f"CLS shape: {cls_feat.shape}"
    assert point_feat.shape == (2, 128, 512), f"Point shape: {point_feat.shape}"


def test_movability_decoder():
    from mars.models.decoders import MovabilityDecoder

    dec = MovabilityDecoder(in_dim=512)
    point_feat = torch.randn(2, 128, 512)
    out = dec(point_feat)
    assert out.shape == (2, 128, 1)


def test_joint_type_decoder():
    from mars.models.decoders import JointTypeDecoder

    dec = JointTypeDecoder(in_dim=512)
    agg_feat = torch.randn(2, 512)
    out = dec(agg_feat)
    assert out.shape == (2, 2)


def test_perception_score_decoder():
    from mars.models.decoders import PerceptionScoreDecoder

    dec = PerceptionScoreDecoder(in_dim=512)
    cls_feat = torch.randn(2, 512)
    out = dec(cls_feat)
    assert out.shape == (2, 1)
    assert (out >= 0).all() and (out <= 1).all()


def test_voting_module():
    from mars.models.decoders import VotingModule

    voter = VotingModule(in_dim=512, hidden_dim=256)
    seed_xyz = torch.randn(2, 128, 3)
    seed_features = torch.randn(2, 128, 512)
    h, u, v, agg_feat = voter(seed_xyz, seed_features)

    assert h.shape == (2, 3)
    assert u.shape == (2, 3)
    assert v.shape == (2, 1)
    assert agg_feat.shape == (2, 512)
    # u should be unit vectors
    assert torch.allclose(torch.norm(u, dim=-1), torch.ones(2), atol=1e-5)


def test_mffp_forward():
    from mars.models.mffp import MFFP

    cfg = {
        "d_model": 512,
        "nhead": 8,
        "num_transformer_layers": 2,
        "num_seed_points": 128,
        "pc_feat_dim": 256,
        "resnet_pretrained": False,
    }
    model = MFFP(cfg)
    rgb = torch.randn(2, 3, 224, 224)
    points = torch.randn(2, 2048, 3)

    outputs = model(rgb, points)

    assert "movability" in outputs
    assert "joint_type" in outputs
    assert "joint_params" in outputs
    assert "perception_score" in outputs
    assert "cls_feature" in outputs
    assert "seed_indices" in outputs

    assert outputs["movability"].shape == (2, 128, 1)
    assert outputs["joint_type"].shape == (2, 2)
    assert outputs["joint_params"]["h"].shape == (2, 3)
    assert outputs["joint_params"]["u"].shape == (2, 3)
    assert outputs["joint_params"]["v"].shape == (2, 1)
    assert outputs["perception_score"].shape == (2, 1)
    assert outputs["cls_feature"].shape == (2, 512)
    assert outputs["seed_indices"].shape == (2, 128)


def test_dqn_agent_forward():
    from mars.models.dqn import DQNAgent

    cfg = {
        "state_dim": 528,  # d_model(512) + camera_onehot(16)
        "num_actions": 16,
        "hidden_dim": 256,
        "lr": 1e-4,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.1,
        "epsilon_decay_steps": 30000,
        "replay_buffer_size": 1000,
        "target_update_freq": 100,
        "batch_size": 32,
    }
    agent = DQNAgent(cfg)

    cls_feat = torch.randn(1, 512)
    camera_onehot = torch.zeros(1, 16)
    camera_onehot[0, 3] = 1.0
    state = torch.cat([cls_feat, camera_onehot], dim=-1)

    q_values = agent.q_network(state)
    assert q_values.shape == (1, 16)


def test_replay_buffer():
    from mars.models.dqn import ReplayBuffer

    buf = ReplayBuffer(capacity=100)
    for i in range(50):
        buf.push(
            state=torch.randn(528),
            action=i % 16,
            reward=float(i),
            next_state=torch.randn(528),
            done=False,
        )
    assert len(buf) == 50

    batch = buf.sample(16)
    assert batch["states"].shape == (16, 528)
    assert batch["actions"].shape == (16,)
    assert batch["rewards"].shape == (16,)
    assert batch["next_states"].shape == (16, 528)
    assert batch["dones"].shape == (16,)


def test_orientation_error():
    from mars.utils.metrics import orientation_error

    u_pred = torch.tensor([[1.0, 0.0, 0.0]])
    u_gt = torch.tensor([[1.0, 0.0, 0.0]])
    err = orientation_error(u_pred, u_gt)
    assert torch.allclose(err, torch.zeros(1), atol=1e-5)

    u_pred = torch.tensor([[-1.0, 0.0, 0.0]])
    err = orientation_error(u_pred, u_gt)
    assert torch.allclose(err, torch.zeros(1), atol=1e-5)

    u_pred = torch.tensor([[0.0, 1.0, 0.0]])
    err = orientation_error(u_pred, u_gt)
    assert torch.allclose(err, torch.tensor([90.0]), atol=0.1)


def test_position_error():
    from mars.utils.metrics import position_error

    h_pred = torch.tensor([[0.0, 0.0, 0.0]])
    u_pred = torch.tensor([[0.0, 0.0, 1.0]])
    h_gt = torch.tensor([[0.0, 0.0, 1.0]])
    u_gt = torch.tensor([[0.0, 0.0, 1.0]])
    err = position_error(h_pred, u_pred, h_gt, u_gt)
    assert torch.allclose(err, torch.zeros(1), atol=1e-5)


def test_direction_loss():
    """Test the angle-based direction loss."""
    from mars.train_mffp import direction_loss

    # Same direction -> 0 loss
    u_pred = torch.tensor([[1.0, 0.0, 0.0]])
    u_gt = torch.tensor([[1.0, 0.0, 0.0]])
    assert direction_loss(u_pred, u_gt).item() < 1e-3

    # Opposite direction -> 0 loss (symmetric)
    u_pred = torch.tensor([[-1.0, 0.0, 0.0]])
    assert direction_loss(u_pred, u_gt).item() < 1e-3

    # Perpendicular -> pi/2 loss
    u_pred = torch.tensor([[0.0, 1.0, 0.0]])
    import math
    assert abs(direction_loss(u_pred, u_gt).item() - math.pi / 2) < 0.01


def test_point_to_line_loss():
    """Test the point-to-line distance loss."""
    from mars.train_mffp import point_to_line_loss

    # Point on the line -> 0 loss
    h_pred = torch.tensor([[0.0, 0.0, 5.0]])
    h_gt = torch.tensor([[0.0, 0.0, 0.0]])
    u_gt = torch.tensor([[0.0, 0.0, 1.0]])
    assert point_to_line_loss(h_pred, h_gt, u_gt).item() < 1e-3

    # Point off the line -> distance
    h_pred = torch.tensor([[1.0, 0.0, 0.0]])
    assert abs(point_to_line_loss(h_pred, h_gt, u_gt).item() - 1.0) < 1e-5
