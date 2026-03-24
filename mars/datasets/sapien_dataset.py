import json
import os

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class SAPIENDataset(Dataset):
    """Dataset for MARS from pre-collected SAPIEN RGB + point cloud data."""

    def __init__(
        self,
        data_root,
        split,
        mode,
        categories,
        num_points=4096,
        image_size=600,
        view_split_config=None,
    ):
        self.data_root = data_root
        self.split = split
        self.mode = mode
        self.num_points = num_points
        self.image_size = image_size
        self.view_split_config = view_split_config or {}

        self.rgb_transform = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        self.samples = []

        # Determine the data directory: when view_split is enabled, read from
        # a unified directory (e.g. "all"); otherwise fall back to the
        # per-split directories (e.g. "train", "val", "test").
        if self.view_split_config.get("enabled"):
            split_dir_name = self.view_split_config.get("split_dir", "all")
        else:
            split_dir_name = split
        split_dir = os.path.join(data_root, split_dir_name)

        for category in categories:
            cat_dir = os.path.join(split_dir, category)
            if not os.path.isdir(cat_dir):
                continue
            for sample_name in sorted(os.listdir(cat_dir)):
                sample_dir = os.path.join(cat_dir, sample_name)
                meta_path = os.path.join(sample_dir, "meta.json")
                if not os.path.isfile(meta_path):
                    continue

                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                valid_views = meta.get(
                    "valid_views",
                    list(range(meta.get("num_views", 16))),
                )

                # Apply view-level split
                split_views = self._get_split_views(valid_views, split)

                if mode == "single_view":
                    for view_idx in split_views:
                        self.samples.append((sample_dir, view_idx))
                else:  # multi_view
                    if len(split_views) > 0:
                        self.samples.append((sample_dir, split_views))

    def _get_split_views(self, valid_views, split):
        """Return the view indices belonging to *split* for one sample.

        When view splitting is disabled (or in multi_view mode with
        ``apply_to_multiview=False``), all valid views are returned.
        """
        if not self.view_split_config.get("enabled"):
            return valid_views

        if self.mode == "multi_view" and not self.view_split_config.get(
            "apply_to_multiview", False
        ):
            return valid_views

        train_ratio = self.view_split_config.get("train_ratio", 0.7)
        val_ratio = self.view_split_config.get("val_ratio", 0.15)
        min_views = self.view_split_config.get("min_views_per_split", 1)

        n_valid = len(valid_views)
        if n_valid < 3:
            # Too few views to split – give everything to train.
            return valid_views if split == "train" else []

        # Sort for determinism, then partition.
        sorted_views = sorted(valid_views)

        n_train = max(min_views, int(n_valid * train_ratio))
        n_val = max(min_views, int(n_valid * val_ratio))

        # Ensure test split gets at least min_views.
        if n_train + n_val > n_valid - min_views:
            n_val = max(min_views, n_valid - n_train - min_views)

        if split == "train":
            return sorted_views[:n_train]
        elif split == "val":
            return sorted_views[n_train : n_train + n_val]
        else:  # test
            return sorted_views[n_train + n_val :]

    def __len__(self):
        return len(self.samples)

    def _load_view(self, sample_dir, view_idx):
        rgb_path = os.path.join(sample_dir, f"rgb_{view_idx:02d}.png")
        points_path = os.path.join(sample_dir, f"points_{view_idx:02d}.npy")

        rgb = Image.open(rgb_path).convert("RGB")
        rgb = self.rgb_transform(rgb)

        points = np.load(points_path).astype(np.float32)
        if len(points) >= self.num_points:
            idx = np.random.choice(len(points), self.num_points, replace=False)
        else:
            idx = np.random.choice(len(points), self.num_points, replace=True)
        points = points[idx]

        return rgb, torch.from_numpy(points)

    def _load_meta(self, sample_dir):
        with open(os.path.join(sample_dir, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta

    def __getitem__(self, idx):
        if self.mode == "single_view":
            sample_dir, view_idx = self.samples[idx]
            meta = self._load_meta(sample_dir)
            rgb, points = self._load_view(sample_dir, view_idx)

            if self.split == "train":
                points, axis, origin = self._augment_rotation(
                    points,
                    np.array(meta["joint_axis"], dtype=np.float32),
                    np.array(meta["joint_origin"], dtype=np.float32),
                )
            else:
                axis = torch.tensor(meta["joint_axis"], dtype=torch.float32)
                origin = torch.tensor(meta["joint_origin"], dtype=torch.float32)

            movable = meta.get("movable", True)
            movability = torch.ones(self.num_points) if movable else torch.zeros(self.num_points)

            return {
                "rgb": rgb,
                "points": points,
                "movability": movability,
                "joint_type": meta["joint_type"],
                "joint_axis": axis,
                "joint_origin": origin,
                "joint_state": torch.tensor([meta["joint_state"]], dtype=torch.float32),
                "category": meta["category"],
                "view_idx": view_idx,
            }

        if self.mode == "multi_view":
            sample_dir, view_indices = self.samples[idx]
            meta = self._load_meta(sample_dir)
            rgb_views = []
            points_views = []

            for view_idx in view_indices:
                rgb, points = self._load_view(sample_dir, view_idx)
                rgb_views.append(rgb)
                points_views.append(points)

            movable = meta.get("movable", True)
            movability = torch.ones(self.num_points) if movable else torch.zeros(self.num_points)

            return {
                "rgb_views": torch.stack(rgb_views),
                "points_views": torch.stack(points_views),
                "movability": movability,
                "joint_type": meta["joint_type"],
                "joint_axis": torch.tensor(meta["joint_axis"], dtype=torch.float32),
                "joint_origin": torch.tensor(meta["joint_origin"], dtype=torch.float32),
                "joint_state": torch.tensor([meta["joint_state"]], dtype=torch.float32),
                "category": meta["category"],
                "num_views": len(view_indices),
            }

        raise ValueError(f"Unsupported mode: {self.mode}")

    def _augment_rotation(self, points, axis, origin):
        """Random rotation around z-axis for training augmentation."""
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = torch.tensor(
            [[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]],
            dtype=torch.float32,
        )

        points = points @ rot.T
        axis = rot @ torch.tensor(axis, dtype=torch.float32)
        origin = rot @ torch.tensor(origin, dtype=torch.float32)

        return points, axis, origin
