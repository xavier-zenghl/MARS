import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_resolve_data_root_uses_movable_data_for_later_stages():
    from mars.train_mffp import resolve_data_root

    cfg = {"data": {"root": "data", "movable_root": "data_movable"}}

    assert resolve_data_root(cfg, stage=1) == "data"
    assert resolve_data_root(cfg, stage=2) == "data_movable"
    assert resolve_data_root(cfg, stage=3) == "data_movable"


def test_train_script_stage1_command_is_not_broken():
    script_path = REPO_ROOT / "scripts" / "train.sh"
    stage1_line = next(
        line for line in script_path.read_text(encoding="utf-8").splitlines()
        if "--stage 1" in line
    )

    assert not stage1_line.rstrip().endswith("\\"), stage1_line


def test_part_point_cloud_is_view_consistent():
    pytest.importorskip("sapien")

    from mars.envs.sapien_env import ArticulationEnv
    from mars.utils.config import load_config

    meta_path = REPO_ROOT / "data" / "all" / "Laptop" / "00000" / "meta.json"
    if not meta_path.exists():
        pytest.skip("Regression sample is not available")

    cfg = load_config(
        str(REPO_ROOT / "configs" / "default.yaml"),
        default_path=str(REPO_ROOT / "configs" / "default.yaml"),
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    env = ArticulationEnv(cfg["env"])

    try:
        env.reset(str(REPO_ROOT / meta["urdf_path"]), joint_state=meta["joint_state"])
        centers = []

        for view_idx in meta["valid_views"]:
            obs = env.set_camera(view_idx)
            points, raw_count = env.get_part_point_cloud(
                obs["depth"],
                obs["seg_link_ids"],
                meta["link_id"],
            )
            if raw_count == 0:
                continue
            centers.append(points.mean(axis=0))

        centers = np.stack(centers)
        total_variance = float(centers.var(axis=0).sum())
        assert total_variance < 0.2, total_variance
    finally:
        env.close()


def test_get_ground_truth_can_target_selected_joint():
    pytest.importorskip("sapien")

    from mars.envs.sapien_env import ArticulationEnv
    from mars.utils.config import load_config

    urdf_path = REPO_ROOT / "data" / "partnet_mobility" / "Table" / "33810" / "mobility.urdf"
    if not urdf_path.exists():
        pytest.skip("Multi-joint regression asset is not available")

    cfg = load_config(
        str(REPO_ROOT / "configs" / "default.yaml"),
        default_path=str(REPO_ROOT / "configs" / "default.yaml"),
    )
    env = ArticulationEnv(cfg["env"])

    try:
        env.reset(str(urdf_path), joint_state=0.0)
        joints = env.articulation.get_active_joints()
        if len(joints) < 2:
            pytest.skip("Regression asset is not multi-joint at runtime")

        target_joint = joints[1]
        target_link_id = target_joint.get_child_link().entity.per_scene_id
        joint_pose = target_joint.get_global_pose()
        rot = joint_pose.to_transformation_matrix()[:3, :3]
        expected_axis = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float32)
        expected_axis = expected_axis / np.linalg.norm(expected_axis)
        expected_origin = np.array(joint_pose.p, dtype=np.float32)
        expected_type = 0 if "revolute" in target_joint.type.lower() else 1

        gt = env.get_ground_truth(target_link_id=target_link_id)

        assert gt is not None
        assert gt["joint_type"] == expected_type
        np.testing.assert_allclose(gt["joint_axis"], expected_axis, atol=1e-5)
        np.testing.assert_allclose(gt["joint_origin"], expected_origin, atol=1e-5)
    finally:
        env.close()


def test_collect_category_uses_selected_link_ground_truth(tmp_path, monkeypatch):
    from mars.datasets import data_collector as dc

    class FakeEnv:
        def __init__(self):
            self.ground_truth_requests = []
            self.current_state = 0.0

        def reset(self, urdf_path, joint_state=None):
            self.current_state = 0.0 if joint_state is None else joint_state

        def get_ground_truth(self, target_link_id=None):
            self.ground_truth_requests.append(target_link_id)
            joint_map = {
                None: {
                    "joint_type": 0,
                    "joint_axis": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "joint_origin": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "joint_state": float(self.current_state),
                    "joint_limit": np.array([[0.0, 1.0]], dtype=np.float32),
                },
                20: {
                    "joint_type": 1,
                    "joint_axis": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                    "joint_origin": np.array([2.0, 0.0, 0.0], dtype=np.float32),
                    "joint_state": float(self.current_state),
                    "joint_limit": np.array([[0.0, 1.0]], dtype=np.float32),
                },
            }
            return joint_map[target_link_id]

        def set_joint_state(self, joint_state):
            self.current_state = joint_state

        def get_links_info(self):
            return [
                {"link_id": 10, "name": "link_0", "movable": False},
                {"link_id": 20, "name": "link_1", "movable": True},
            ]

        def set_camera(self, view_idx):
            del view_idx
            return {
                "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                "depth": np.ones((4, 4), dtype=np.float32),
                "seg_link_ids": np.zeros((4, 4), dtype=np.int32),
                "position": np.zeros((4, 4, 4), dtype=np.float32),
            }

        def get_part_point_cloud(self, depth, seg_link_ids, target_link_id, num_points=4096, position=None):
            del depth, seg_link_ids, target_link_id, num_points, position
            return np.zeros((4096, 3), dtype=np.float32), 4096

    monkeypatch.setattr(dc, "MIN_VALID_VIEWS", 1)

    urdf_dir = tmp_path / "urdfs" / "TestCategory" / "00001"
    urdf_dir.mkdir(parents=True)
    (urdf_dir / "mobility.urdf").write_text("<robot/>", encoding="utf-8")

    output_dir = tmp_path / "out"
    dc.collect_category(
        env=FakeEnv(),
        urdf_dir=str(tmp_path / "urdfs"),
        category="TestCategory",
        output_dir=str(output_dir),
        num_samples=1,
        num_views=1,
        movable_only=True,
    )

    meta_path = output_dir / "TestCategory" / "00000" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["link_id"] == 20
    assert meta["joint_type"] == 1
    np.testing.assert_allclose(meta["joint_axis"], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(meta["joint_origin"], [2.0, 0.0, 0.0], atol=1e-6)



def test_compute_e2e_losses_masks_static_joint_targets():
    from mars.train_mffp import compute_e2e_losses

    outputs = {
        "seed_indices": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "movability": torch.zeros(2, 2, 1),
        "joint_type": torch.tensor([[20.0, -20.0], [20.0, -20.0]]),
        "joint_params": {
            "u": torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            "h": torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            "v": torch.tensor([[10.0], [0.0]]),
        },
    }
    batch = {
        "movability": torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        "joint_type": torch.tensor([1, 0], dtype=torch.long),
        "joint_axis": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "joint_origin": torch.zeros(2, 3),
        "joint_state": torch.tensor([[0.0], [0.0]]),
    }
    weights = {"mov": 0.0, "type": 1.0, "ori": 1.0, "pos": 1.0, "state": 1.0}

    losses = compute_e2e_losses(outputs, batch, weights)

    assert losses["movable_mask"].tolist() == [False, True]
    assert losses["loss"].item() < 1e-3
    assert losses["loss_type"].item() < 1e-4
    assert losses["loss_ori"].item() < 1e-3
    assert losses["loss_pos"].item() < 2e-4
    assert losses["loss_state"].item() < 1e-4



def test_validate_e2e_ignores_static_joint_metrics():
    from mars.train_mffp import validate_e2e

    class DummyModel:
        def eval(self):
            return self

        def __call__(self, rgb, points):
            del rgb, points
            return {
                "seed_indices": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
                "movability": torch.zeros(2, 2, 1),
                "joint_type": torch.tensor([[20.0, -20.0], [20.0, -20.0]]),
                "joint_params": {
                    "u": torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
                    "h": torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                    "v": torch.tensor([[10.0], [0.0]]),
                },
            }

    batch = {
        "rgb": torch.zeros(2, 3, 4, 4),
        "points": torch.zeros(2, 2, 3),
        "movability": torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        "joint_type": torch.tensor([1, 0], dtype=torch.long),
        "joint_axis": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "joint_origin": torch.zeros(2, 3),
        "joint_state": torch.tensor([[0.0], [0.0]]),
    }
    cfg = {"e2e": {"loss_weights": {"mov": 0.0, "type": 1.0, "ori": 1.0, "pos": 1.0, "state": 1.0}}}

    metrics = validate_e2e(DummyModel(), [batch], cfg, torch.device("cpu"))

    assert metrics["loss"] < 1e-3
    assert metrics["type_acc"] == 1.0
    assert metrics["ori_err"] == 0.0
    assert metrics["pos_err"] == 0.0
    assert metrics["state_err"] == 0.0


def test_validate_stage1_uses_sample_level_movability_metrics(monkeypatch):
    from mars import train_mffp

    monkeypatch.setattr(train_mffp, "movability_ap", lambda pred, gt: 0.0)
    validate_stage1 = train_mffp.validate_stage1

    class DummyModel:
        def eval(self):
            return self

        def __call__(self, rgb, points):
            del rgb, points
            return {
                "seed_indices": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
                "movability": torch.tensor([[[3.0], [-1.0]], [[-3.0], [1.0]]]),
            }

    batch = {
        "rgb": torch.zeros(2, 3, 4, 4),
        "points": torch.zeros(2, 2, 3),
        "movability": torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
    }

    metrics = validate_stage1(DummyModel(), [batch], torch.device("cpu"))

    assert metrics["acc"] == 1.0
    assert metrics["loss"] < 0.35



def test_feature_fusion_uses_seed_positions():
    from mars.models.feature_fusion import FeatureFusionBlock

    torch.manual_seed(0)
    block = FeatureFusionBlock(d_model=8, nhead=2, num_layers=1, dropout=0.0)
    block.eval()

    point_features = torch.zeros(1, 2, 8)
    seed_xyz_a = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    seed_xyz_b = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])

    _, fused_a = block(point_features, seed_xyz_a)
    _, fused_b = block(point_features, seed_xyz_b)

    assert not torch.allclose(fused_a, fused_b)



def test_validate_stage1_uses_sample_movability_head_when_available(monkeypatch):
    from mars import train_mffp

    monkeypatch.setattr(train_mffp, "movability_ap", lambda pred, gt: 0.0)
    validate_stage1 = train_mffp.validate_stage1

    class DummyModel:
        def eval(self):
            return self

        def __call__(self, rgb, points):
            del rgb, points
            return {
                "movability": torch.tensor([[[ -5.0], [ -5.0]], [[5.0], [5.0]]]),
                "sample_movability": torch.tensor([[5.0], [-5.0]]),
            }

    batch = {
        "rgb": torch.zeros(2, 3, 4, 4),
        "points": torch.zeros(2, 2, 3),
        "movability": torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
    }

    metrics = validate_stage1(DummyModel(), [batch], torch.device("cpu"))

    assert metrics["acc"] == 1.0
    assert metrics["loss"] < 0.1

