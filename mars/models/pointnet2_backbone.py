import torch
import torch.nn as nn


def square_distance(src, dst):
    """Squared Euclidean distance between every pair of points.

    Args:
        src: (B, N, C)
        dst: (B, M, C)
    Returns:
        dist: (B, N, M)
    """
    return torch.cdist(src, dst, p=2.0).pow(2)


def farthest_point_sample(xyz, npoint):
    """Iterative farthest point sampling.

    Args:
        xyz: (B, N, 3) point coordinates.
        npoint: number of points to sample.
    Returns:
        centroids: (B, npoint) sampled point indices.
    """
    device = xyz.device
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)  # (B, N)
        distance = torch.min(distance, dist)
        farthest = distance.argmax(dim=-1)  # (B,)

    return centroids


def index_points(points, idx):
    """Gather points by index.

    Args:
        points: (B, N, C)
        idx: (B, S) or (B, S, K)
    Returns:
        indexed: (B, S, C) or (B, S, K, C)
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = (
        torch.arange(B, dtype=torch.long, device=device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_indices, idx, :]


class PointNetSetAbstraction(nn.Module):
    """Set Abstraction module: FPS + KNN grouping + shared MLP + max pool."""

    def __init__(self, npoint, nsample, in_channel, mlp_channels):
        super().__init__()
        self.npoint = npoint
        self.nsample = nsample

        layers = []
        last_channel = in_channel + 3  # features + relative xyz
        for out_channel in mlp_channels:
            layers.append(nn.Conv2d(last_channel, out_channel, 1, bias=False))
            layers.append(nn.BatchNorm2d(out_channel))
            layers.append(nn.ReLU(inplace=True))
            last_channel = out_channel
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, features):
        """
        Args:
            xyz: (B, N, 3)
            features: (B, N, C) or None
        Returns:
            new_xyz: (B, npoint, 3)
            new_features: (B, npoint, C_out)
            fps_idx: (B, npoint) indices into input xyz
        """
        fps_idx = farthest_point_sample(xyz, self.npoint)  # (B, npoint)
        new_xyz = index_points(xyz, fps_idx)  # (B, npoint, 3)

        # KNN grouping
        dists = square_distance(new_xyz, xyz)  # (B, npoint, N)
        _, group_idx = dists.topk(self.nsample, dim=-1, largest=False)  # (B, npoint, K)

        grouped_xyz = index_points(xyz, group_idx) - new_xyz.unsqueeze(2)  # (B, npoint, K, 3)

        if features is not None:
            grouped_features = index_points(features, group_idx)  # (B, npoint, K, C)
            grouped_input = torch.cat([grouped_xyz, grouped_features], dim=-1)
        else:
            grouped_input = grouped_xyz

        # (B, npoint, K, C_in) -> (B, C_in, K, npoint) for Conv2d
        grouped_input = grouped_input.permute(0, 3, 2, 1)
        new_features = self.mlp(grouped_input)  # (B, C_out, K, npoint)
        new_features = new_features.max(dim=2)[0]  # (B, C_out, npoint)
        new_features = new_features.permute(0, 2, 1)  # (B, npoint, C_out)

        return new_xyz, new_features, fps_idx


class PointNetFeaturePropagation(nn.Module):
    """Feature Propagation module: inverse-distance interpolation + MLP."""

    def __init__(self, in_channel, mlp_channels):
        super().__init__()
        layers = []
        last_channel = in_channel
        for out_channel in mlp_channels:
            layers.append(nn.Conv1d(last_channel, out_channel, 1, bias=False))
            layers.append(nn.BatchNorm1d(out_channel))
            layers.append(nn.ReLU(inplace=True))
            last_channel = out_channel
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1, xyz2, features1, features2):
        """Propagate features from xyz2 (fewer points) to xyz1 (more points).

        Args:
            xyz1: (B, N, 3) target points (more points)
            xyz2: (B, S, 3) source points (fewer points)
            features1: (B, N, C1) skip-connection features at target level
            features2: (B, S, C2) features to propagate from source level
        Returns:
            new_features: (B, N, C_out)
        """
        B, N, _ = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated = features2.expand(-1, N, -1)
        else:
            dists = square_distance(xyz1, xyz2)  # (B, N, S)
            dists, idx = dists.topk(3, dim=-1, largest=False)  # (B, N, 3)

            dist_recip = 1.0 / (dists + 1e-8)
            weight = dist_recip / dist_recip.sum(dim=-1, keepdim=True)  # (B, N, 3)

            interpolated = torch.sum(
                index_points(features2, idx) * weight.unsqueeze(-1), dim=2
            )  # (B, N, C2)

        if features1 is not None:
            new_features = torch.cat([features1, interpolated], dim=-1)
        else:
            new_features = interpolated

        # (B, N, C) -> (B, C, N) for Conv1d
        new_features = new_features.permute(0, 2, 1)
        new_features = self.mlp(new_features)
        new_features = new_features.permute(0, 2, 1)  # (B, N, C_out)

        return new_features


class PointNet2Backbone(nn.Module):
    """PointNet++ backbone with Set Abstraction and Feature Propagation.

    4 SA layers progressively downsample: N -> 512 -> 128 -> 64 -> 16
    2 FP layers upsample back to 128 seed points with rich features.

    Args:
        in_channels: extra per-point feature channels (0 = xyz only).
        out_channels: output feature dimension per seed point.
        num_seed_points: number of seed points to output (default 128).
    """

    def __init__(self, in_channels=0, out_channels=256, num_seed_points=128):
        super().__init__()
        self.num_seed_points = num_seed_points

        # SA layers: N -> 512 -> 128 -> 64 -> 16
        self.sa1 = PointNetSetAbstraction(
            npoint=512, nsample=32, in_channel=in_channels, mlp_channels=[64, 64, 128]
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=num_seed_points,
            nsample=32,
            in_channel=128,
            mlp_channels=[128, 128, 256],
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=64, nsample=32, in_channel=256, mlp_channels=[256, 256, 512]
        )
        self.sa4 = PointNetSetAbstraction(
            npoint=16, nsample=32, in_channel=512, mlp_channels=[512, 512, 1024]
        )

        # FP layers: 16 -> 64 -> 128 (seed points)
        self.fp1 = PointNetFeaturePropagation(
            in_channel=1024 + 512, mlp_channels=[512, 512]
        )
        self.fp2 = PointNetFeaturePropagation(
            in_channel=512 + 256, mlp_channels=[256, out_channels]
        )

    def forward(self, xyz, features=None):
        """
        Args:
            xyz: (B, N, 3) point cloud coordinates.
            features: optional (B, N, C_in) extra per-point attributes.
        Returns:
            seed_xyz: (B, num_seed_points, 3)
            seed_features: (B, num_seed_points, out_channels)
            seed_indices: (B, num_seed_points) indices into original xyz
        """
        # SA layers (downsample)
        xyz1, feat1, idx1 = self.sa1(xyz, features)  # (B, 512, 3), (B, 512, 128)
        xyz2, feat2, idx2 = self.sa2(xyz1, feat1)  # (B, 128, 3), (B, 128, 256)
        xyz3, feat3, _ = self.sa3(xyz2, feat2)  # (B, 64, 3), (B, 64, 512)
        xyz4, feat4, _ = self.sa4(xyz3, feat3)  # (B, 16, 3), (B, 16, 1024)

        # FP layers (upsample back to seed point level)
        fp1_feat = self.fp1(xyz3, xyz4, feat3, feat4)  # (B, 64, 512)
        seed_features = self.fp2(xyz2, xyz3, feat2, fp1_feat)  # (B, 128, out_channels)

        seed_xyz = xyz2
        # Map seed point indices back to original point cloud
        seed_indices = torch.gather(idx1, 1, idx2)  # (B, 128)

        return seed_xyz, seed_features, seed_indices
