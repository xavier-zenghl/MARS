"""Visualize point clouds, RGB images, and joint annotations from the MARS dataset.

Usage:
    # List samples in a split/category
    python tools/visualize_pointcloud.py --split train --category Laptop --list

    # Visualize a specific sample (default view)
    python tools/visualize_pointcloud.py --split train --category Laptop --sample 0

    # Visualize with joint axis overlay
    python tools/visualize_pointcloud.py --split train --category Laptop --sample 0 --view 3 --show-axis

    # Skip RGB display
    python tools/visualize_pointcloud.py --split train --category Laptop --sample 0 --no-rgb
"""

import argparse
import json
import os
import sys

import numpy as np


def get_sample_dirs(data_root, split, category):
    """Return sorted list of sample directories for a given split/category."""
    cat_dir = os.path.join(data_root, split, category)
    if not os.path.isdir(cat_dir):
        print(f"Error: directory not found: {cat_dir}")
        sys.exit(1)

    dirs = []
    for name in sorted(os.listdir(cat_dir)):
        sample_dir = os.path.join(cat_dir, name)
        meta_path = os.path.join(sample_dir, "meta.json")
        if os.path.isdir(sample_dir) and os.path.isfile(meta_path):
            dirs.append(sample_dir)

    if not dirs:
        print(f"No samples found in {cat_dir}")
        sys.exit(1)

    return dirs


def load_meta(sample_dir):
    """Load meta.json from a sample directory."""
    with open(os.path.join(sample_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def list_samples(data_root, split, category):
    """Print a table of all samples in the given split/category."""
    dirs = get_sample_dirs(data_root, split, category)

    print(f"\n{'idx':>4}  {'sample_name':<20} {'movable':<10} {'joint_type':<12} {'valid_views'}")
    print("-" * 72)

    for i, sample_dir in enumerate(dirs):
        meta = load_meta(sample_dir)
        name = os.path.basename(sample_dir)
        movable = meta.get("movable", False)
        joint_type = meta.get("joint_type", "?")
        valid_views = meta.get("valid_views", [])
        print(f"{i:>4}  {name:<20} {str(movable):<10} {joint_type:<12} {len(valid_views)} {valid_views}")

    print(f"\nTotal: {len(dirs)} samples")


def visualize(data_root, split, category, sample_idx, view_idx, show_axis, no_rgb, num_points):
    """Visualize point cloud and optionally RGB image for a sample."""
    import open3d as o3d

    dirs = get_sample_dirs(data_root, split, category)
    if sample_idx < 0 or sample_idx >= len(dirs):
        print(f"Error: sample index {sample_idx} out of range [0, {len(dirs) - 1}]")
        sys.exit(1)

    sample_dir = dirs[sample_idx]
    meta = load_meta(sample_dir)
    sample_name = os.path.basename(sample_dir)
    valid_views = meta.get("valid_views", list(range(meta.get("num_views", 16))))

    # Determine view index
    if view_idx is None:
        if not valid_views:
            print(f"Error: no valid views for sample {sample_name}")
            sys.exit(1)
        view_idx = valid_views[0]
    elif view_idx not in valid_views:
        print(f"Warning: view {view_idx} not in valid_views {valid_views}")

    # Load point cloud
    points_path = os.path.join(sample_dir, f"points_{view_idx:02d}.npy")
    if not os.path.isfile(points_path):
        print(f"Error: point cloud not found: {points_path}")
        sys.exit(1)

    points = np.load(points_path).astype(np.float32)

    # Subsample if requested
    if num_points > 0 and len(points) > num_points:
        idx = np.random.choice(len(points), num_points, replace=False)
        points = points[idx]

    # Print sample info
    movable = meta.get("movable", False)
    print(f"\nSample: {sample_name} (idx={sample_idx})")
    print(f"  Category:    {category}")
    print(f"  Movable:     {movable}")
    print(f"  Joint type:  {meta.get('joint_type', '?')}")
    print(f"  View:        {view_idx}")
    print(f"  Points:      {len(points)}")
    print(f"  Valid views: {valid_views}")

    # Build point cloud geometry
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Color: movable → blue, not movable → red
    if movable:
        colors = np.tile([0.2, 0.4, 1.0], (len(points), 1))
    else:
        colors = np.tile([1.0, 0.2, 0.2], (len(points), 1))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    geometries = [pcd]

    # Optionally add joint axis and origin
    if show_axis:
        joint_origin = np.array(meta.get("joint_origin", [0, 0, 0]), dtype=np.float64)
        joint_axis = np.array(meta.get("joint_axis", [0, 0, 1]), dtype=np.float64)

        # Normalize axis
        axis_norm = np.linalg.norm(joint_axis)
        if axis_norm > 1e-6:
            joint_axis = joint_axis / axis_norm

        # Create sphere at joint origin
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        sphere.translate(joint_origin)
        sphere.paint_uniform_color([0.0, 1.0, 0.0])  # green
        sphere.compute_vertex_normals()
        geometries.append(sphere)

        # Create arrow for joint axis
        arrow = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.005,
            cone_radius=0.01,
            cylinder_height=0.15,
            cone_height=0.03,
        )
        # Arrow points along +Z by default; rotate to align with joint_axis
        z_axis = np.array([0.0, 0.0, 1.0])
        v = np.cross(z_axis, joint_axis)
        c = np.dot(z_axis, joint_axis)

        if np.linalg.norm(v) < 1e-6:
            # Axes are parallel
            if c > 0:
                R = np.eye(3)
            else:
                # 180-degree rotation around any perpendicular axis
                R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)
        else:
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

        arrow.rotate(R, center=(0, 0, 0))
        arrow.translate(joint_origin)
        arrow.paint_uniform_color([1.0, 1.0, 0.0])  # yellow
        arrow.compute_vertex_normals()
        geometries.append(arrow)

        print(f"  Joint origin: {joint_origin.tolist()}")
        print(f"  Joint axis:   {joint_axis.tolist()}")

    # Show RGB image
    if not no_rgb:
        rgb_path = os.path.join(sample_dir, f"rgb_{view_idx:02d}.png")
        if os.path.isfile(rgb_path):
            import matplotlib.pyplot as plt
            from PIL import Image

            img = Image.open(rgb_path).convert("RGB")
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            ax.imshow(np.array(img))
            ax.set_title(f"{sample_name} | view {view_idx} | {'movable' if movable else 'fixed'}")
            ax.axis("off")
            plt.tight_layout()
            plt.show(block=False)
        else:
            print(f"  RGB not found: {rgb_path}")

    # Show point cloud
    print("\nOpening Open3D viewer... (close window to exit)")
    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"{sample_name} | view {view_idx} | {'movable' if movable else 'fixed'}",
        width=800,
        height=600,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize point clouds and RGB images from the MARS dataset"
    )
    parser.add_argument(
        "--data-root", type=str, default="data",
        help="Data root directory (default: data)",
    )
    parser.add_argument(
        "--split", type=str, default="train",
        help="Dataset split: train/val/test (default: train)",
    )
    parser.add_argument(
        "--category", type=str, required=True,
        help="Object category (e.g. Laptop, Fridge)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Sample index to visualize (mutually exclusive with --list)",
    )
    parser.add_argument(
        "--view", type=int, default=None,
        help="View index (default: first valid view)",
    )
    parser.add_argument(
        "--show-axis", action="store_true",
        help="Show joint axis and origin annotations",
    )
    parser.add_argument(
        "--no-rgb", action="store_true",
        help="Do not display the RGB image",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all samples in the split/category (no visualization)",
    )
    parser.add_argument(
        "--num-points", type=int, default=0,
        help="Number of points to subsample (0 = show all, default: 0)",
    )
    args = parser.parse_args()

    # Validate mutually exclusive options
    if args.list and args.sample is not None:
        parser.error("--list and --sample are mutually exclusive")

    if args.list:
        list_samples(args.data_root, args.split, args.category)
    elif args.sample is not None:
        visualize(
            args.data_root, args.split, args.category,
            args.sample, args.view, args.show_axis, args.no_rgb, args.num_points,
        )
    else:
        parser.error("Either --list or --sample is required")


if __name__ == "__main__":
    main()
