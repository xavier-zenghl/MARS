import json

import numpy as np
import pytest


def _create_mock_samples(base_dir, category, num_samples, num_views=16):
    """Helper to create mock samples under a given base directory."""
    for sample_idx in range(num_samples):
        sample_dir = base_dir / category / f"{sample_idx:05d}"
        sample_dir.mkdir(parents=True)
        for view_idx in range(num_views):
            from PIL import Image

            rgb = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(str(sample_dir / f"rgb_{view_idx:02d}.png"))
            np.save(
                str(sample_dir / f"depth_{view_idx:02d}.npy"),
                np.random.rand(10, 10).astype(np.float32),
            )
            np.save(
                str(sample_dir / f"points_{view_idx:02d}.npy"),
                np.random.rand(4096, 3).astype(np.float32),
            )
        meta = {
            "category": category,
            "joint_type": 0,
            "joint_axis": [0.0, 0.0, 1.0],
            "joint_origin": [0.0, 0.0, 0.0],
            "joint_state": 0.5,
            "num_views": num_views,
        }
        with open(str(sample_dir / "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)


@pytest.fixture
def mock_data(tmp_path):
    """Create minimal mock dataset with train/val split directories."""
    for split in ["train", "val"]:
        _create_mock_samples(tmp_path / split, "Laptop", num_samples=5)
    return tmp_path


@pytest.fixture
def mock_data_all(tmp_path):
    """Create mock dataset with a unified 'all' directory for view-level splitting."""
    _create_mock_samples(tmp_path / "all", "Laptop", num_samples=5)
    return tmp_path


# ------------------------------------------------------------------
# Original tests (sample-level split, view_split disabled)
# ------------------------------------------------------------------


def test_single_view_dataset(mock_data):
    from mars.datasets.sapien_dataset import SAPIENDataset

    ds = SAPIENDataset(
        data_root=str(mock_data),
        split="train",
        mode="single_view",
        categories=["Laptop"],
        num_points=4096,
        image_size=600,
    )
    assert len(ds) > 0

    sample = ds[0]
    assert "rgb" in sample
    assert "points" in sample
    assert "joint_type" in sample
    assert "joint_axis" in sample
    assert sample["rgb"].shape[0] == 3
    assert sample["points"].shape == (4096, 3)


def test_multi_view_dataset(mock_data):
    from mars.datasets.sapien_dataset import SAPIENDataset

    ds = SAPIENDataset(
        data_root=str(mock_data),
        split="train",
        mode="multi_view",
        categories=["Laptop"],
        num_points=4096,
        image_size=600,
    )
    sample = ds[0]
    assert sample["rgb_views"].shape[0] == 16
    assert sample["points_views"].shape == (16, 4096, 3)


# ------------------------------------------------------------------
# View-level split tests
# ------------------------------------------------------------------


def test_view_split_fixed_ratio(mock_data_all):
    """Views are partitioned across train/val/test with no overlap."""
    from mars.datasets.sapien_dataset import SAPIENDataset

    view_split_config = {
        "enabled": True,
        "strategy": "fixed_ratio",
        "split_dir": "all",
        "train_ratio": 0.7,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "min_views_per_split": 1,
    }

    datasets = {}
    for split in ("train", "val", "test"):
        datasets[split] = SAPIENDataset(
            data_root=str(mock_data_all),
            split=split,
            mode="single_view",
            categories=["Laptop"],
            num_points=4096,
            image_size=600,
            view_split_config=view_split_config,
        )

    # Collect per-sample view indices for each split.
    split_views = {}
    for split_name, ds in datasets.items():
        views_by_sample = {}
        for sample_dir, view_idx in ds.samples:
            views_by_sample.setdefault(sample_dir, []).append(view_idx)
        split_views[split_name] = views_by_sample

    all_samples = (
        set(split_views["train"])
        | set(split_views["val"])
        | set(split_views["test"])
    )

    for sample_dir in all_samples:
        train_v = set(split_views["train"].get(sample_dir, []))
        val_v = set(split_views["val"].get(sample_dir, []))
        test_v = set(split_views["test"].get(sample_dir, []))

        assert train_v.isdisjoint(val_v), f"Train-Val overlap in {sample_dir}"
        assert train_v.isdisjoint(test_v), f"Train-Test overlap in {sample_dir}"
        assert val_v.isdisjoint(test_v), f"Val-Test overlap in {sample_dir}"

        # All valid views (0..15) should be covered.
        assert train_v | val_v | test_v == set(range(16)), (
            f"Not all views covered for {sample_dir}"
        )

    # Sanity: train should have the most views.
    total_train = sum(len(v) for v in split_views["train"].values())
    total_val = sum(len(v) for v in split_views["val"].values())
    total_test = sum(len(v) for v in split_views["test"].values())
    assert total_train > total_val
    assert total_train > total_test


def test_view_split_disabled_falls_back(mock_data):
    """When view_split is disabled the dataset uses the split directory as before."""
    from mars.datasets.sapien_dataset import SAPIENDataset

    ds = SAPIENDataset(
        data_root=str(mock_data),
        split="train",
        mode="single_view",
        categories=["Laptop"],
        num_points=4096,
        image_size=600,
        view_split_config={"enabled": False},
    )
    # 5 samples * 16 views
    assert len(ds) == 80


def test_multiview_no_split(mock_data_all):
    """multi_view mode with apply_to_multiview=False keeps all views."""
    from mars.datasets.sapien_dataset import SAPIENDataset

    view_split_config = {
        "enabled": True,
        "strategy": "fixed_ratio",
        "split_dir": "all",
        "apply_to_multiview": False,
    }

    ds = SAPIENDataset(
        data_root=str(mock_data_all),
        split="train",
        mode="multi_view",
        categories=["Laptop"],
        num_points=4096,
        image_size=600,
        view_split_config=view_split_config,
    )

    for i in range(min(3, len(ds))):
        sample = ds[i]
        assert sample["num_views"] == 16, (
            f"Expected 16 views but got {sample['num_views']}"
        )
