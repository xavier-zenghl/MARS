#!/usr/bin/env python
"""Merge train/val/test directories into a single data/all/ directory."""

import argparse
import shutil
from pathlib import Path


def merge_splits(data_root="data", target_dir="all"):
    """Move samples from train/val/test into a unified all/ directory."""
    data_path = Path(data_root)
    target_path = data_path / target_dir
    target_path.mkdir(exist_ok=True)

    splits = ["train", "val", "test"]
    moved = 0

    for split in splits:
        split_path = data_path / split
        if not split_path.exists():
            print(f"Warning: {split_path} does not exist, skipping")
            continue

        for category_dir in sorted(split_path.iterdir()):
            if not category_dir.is_dir():
                continue

            category_name = category_dir.name
            target_category = target_path / category_name
            target_category.mkdir(exist_ok=True)

            for sample_dir in sorted(category_dir.iterdir()):
                if not sample_dir.is_dir():
                    continue

                sample_name = sample_dir.name
                target_sample = target_category / sample_name

                if target_sample.exists():
                    print(f"Warning: {target_sample} already exists, skipping")
                    continue

                print(f"Moving {sample_dir} -> {target_sample}")
                shutil.move(str(sample_dir), str(target_sample))
                moved += 1

    print(f"\nMerge complete. Moved {moved} samples to {target_path}")
    print("You can now delete the empty train/val/test directories if desired.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge train/val/test into all/")
    parser.add_argument("--data_root", default="data", help="Data root directory")
    parser.add_argument("--target_dir", default="all", help="Target directory name")
    args = parser.parse_args()

    merge_splits(args.data_root, args.target_dir)
