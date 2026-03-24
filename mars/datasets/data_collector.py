import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from mars.envs.sapien_env import ArticulationEnv

# Config category name -> PartNet-Mobility download directory name
CATEGORY_DIR_MAP = {
    "Fridge": "Refrigerator",
    "Drawer": "StorageFurniture",
}

# Minimum number of raw points for a view to be considered valid.
# Must be >= num_points (4096) to avoid padded/duplicated points.
MIN_RAW_POINTS = 4096

# Minimum number of valid views required to keep a sample.
# Samples with fewer valid views are discarded entirely.
MIN_VALID_VIEWS = 4


def _select_link(links_info, movable_only):
    """Select a random link from the list.

    Args:
        links_info: list of dicts with keys link_id, name, movable.
        movable_only: if True, only consider movable links.

    Returns:
        Selected link info dict, or None if no suitable link.
    """
    candidates = [l for l in links_info if l["movable"]] if movable_only else links_info
    if not candidates:
        return None
    return candidates[np.random.randint(len(candidates))]


def _set_selected_joint_state(env, joint_state, target_link_id=None):
    """Set the selected joint when the environment supports link-targeted control."""
    try:
        env.set_joint_state(joint_state, target_link_id=target_link_id)
    except TypeError:
        env.set_joint_state(joint_state)


def collect_category(
    env, urdf_dir, category, output_dir, num_samples, num_views=16, movable_only=False
):
    """Collect per-part data for one object category."""
    cat_dir = Path(output_dir) / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    dir_name = CATEGORY_DIR_MAP.get(category, category)
    urdf_search_dir = Path(urdf_dir) / dir_name
    urdf_list = sorted(urdf_search_dir.glob("*/mobility.urdf"))

    if not urdf_list:
        print(f"Warning: No URDFs in {urdf_search_dir}, searching all of {urdf_dir}")
        urdf_list = sorted(Path(urdf_dir).glob("**/mobility.urdf"))

    if not urdf_list:
        raise FileNotFoundError(f"No URDF files found for category {category}")

    sample_idx = 0
    attempt = 0
    max_attempts = num_samples * 3  # prevent infinite loop

    pbar = tqdm(total=num_samples, desc=f"{category}")
    while sample_idx < num_samples and attempt < max_attempts:
        attempt += 1

        urdf_path = str(urdf_list[attempt % len(urdf_list)])

        try:
            env.reset(urdf_path, joint_state=0.0)

            links_info = env.get_links_info()
            link = _select_link(links_info, movable_only)
            if link is None:
                continue

            target_link_id = link["link_id"]
            gt = (
                env.get_ground_truth(target_link_id=target_link_id)
                if link["movable"]
                else env.get_ground_truth()
            )
            if gt is None:
                continue

            # Map uniform(0,1) to the selected joint limits [low, high]
            limits = gt["joint_limit"]  # [[low, high]]
            low, high = float(limits[0][0]), float(limits[0][1])
            joint_state = low + np.random.uniform() * (high - low)

            # Set the randomised joint state and re-render
            _set_selected_joint_state(
                env,
                joint_state,
                target_link_id=target_link_id if link["movable"] else None,
            )

            # Re-fetch ground truth with the selected joint state
            gt = (
                env.get_ground_truth(target_link_id=target_link_id)
                if link["movable"]
                else env.get_ground_truth()
            )
            if gt is None:
                continue

            # Collect views, skipping those where the link is barely visible
            sample_dir = cat_dir / f"{sample_idx:05d}"
            sample_dir.mkdir(exist_ok=True)

            valid_view_count = 0
            valid_views = []
            for view_idx in range(num_views):
                obs = env.set_camera(view_idx)

                part_points, raw_count = env.get_part_point_cloud(
                    obs["depth"],
                    obs["seg_link_ids"],
                    target_link_id,
                    position=obs["position"],
                )

                if raw_count < MIN_RAW_POINTS:
                    # Still save rgb so view indices stay consistent,
                    # but mark points as invalid (all zeros).
                    part_points = np.zeros((4096, 3), dtype=np.float32)
                else:
                    valid_view_count += 1
                    valid_views.append(view_idx)

                img = Image.fromarray(obs["rgb"])
                img.save(str(sample_dir / f"rgb_{view_idx:02d}.png"))
                np.save(str(sample_dir / f"points_{view_idx:02d}.npy"), part_points)

            # Require minimum number of valid views for this sample
            if valid_view_count < MIN_VALID_VIEWS:
                # Clean up low-quality sample
                import shutil

                shutil.rmtree(sample_dir, ignore_errors=True)
                print(
                    f"Warning: Discarded sample (only {valid_view_count}/{MIN_VALID_VIEWS} "
                    f"valid views) for {category}"
                )
                continue

            meta = {
                "urdf_path": urdf_path,
                "category": category,
                "joint_type": int(gt["joint_type"]),
                "joint_axis": gt["joint_axis"].tolist(),
                "joint_origin": gt["joint_origin"].tolist(),
                "joint_state": gt["joint_state"],
                "num_views": num_views,
                "valid_views": valid_views,
                "movable": link["movable"],
                "link_name": link["name"],
                "link_id": int(link["link_id"]),
            }
            with open(str(sample_dir / "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            sample_idx += 1
            pbar.update(1)

        except Exception as exc:
            print(f"Error collecting {category} sample (attempt {attempt}): {exc}")
            continue

    pbar.close()
    if sample_idx < num_samples:
        print(
            f"Warning: Only collected {sample_idx}/{num_samples} samples "
            f"for {category} after {max_attempts} attempts."
        )


def main():
    parser = argparse.ArgumentParser(description="Collect MARS training data from SAPIEN")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--urdf_dir",
        type=str,
        required=True,
        help="Path to PartNet-Mobility dataset",
    )
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--categories", type=str, default="all", help="Comma-separated or 'all'")
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_val", type=int, default=1000)
    parser.add_argument("--num_test", type=int, default=1000)
    parser.add_argument(
        "--movable_only",
        action="store_true",
        help="Only collect movable parts (for Stage 2 data)",
    )
    args = parser.parse_args()

    from mars.utils.config import load_config

    cfg = load_config(args.config)

    all_categories = cfg["data"]["categories"]["revolute"] + cfg["data"]["categories"]["prismatic"]
    if args.categories == "all":
        categories = all_categories
    else:
        categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    env = ArticulationEnv(cfg["env"])

    # 统一输出到 all/ 目录（默认行为）
    all_dir = os.path.join(args.output_dir, "all")
    total_samples = args.num_train + args.num_val + args.num_test

    for category in categories:
        print(f"Collecting {category} ({total_samples} samples)...")
        collect_category(
            env,
            args.urdf_dir,
            category,
            all_dir,
            total_samples,
            movable_only=args.movable_only,
        )

    env.close()
    print("Data collection complete.")


if __name__ == "__main__":
    main()
