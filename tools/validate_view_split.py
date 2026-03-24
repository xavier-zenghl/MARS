#!/usr/bin/env python
"""Validate correctness of view-level splitting and data integrity."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def validate_view_split(data_root="data", split_dir="all",
                        train_ratio=0.7, val_ratio=0.15, min_views=1):
    """Check that the fixed-ratio view split has no overlaps and covers all views."""
    data_path = Path(data_root) / split_dir

    sample_views = {}
    total_views = {"train": 0, "val": 0, "test": 0}
    issues = []

    for category_dir in sorted(data_path.iterdir()):
        if not category_dir.is_dir():
            continue
        for sample_dir in sorted(category_dir.iterdir()):
            if not sample_dir.is_dir():
                continue

            meta_path = sample_dir / "meta.json"
            if not meta_path.exists():
                continue

            with open(meta_path) as f:
                meta = json.load(f)

            valid_views = meta.get("valid_views", list(range(meta.get("num_views", 16))))
            sorted_views = sorted(valid_views)
            n_valid = len(sorted_views)

            if n_valid < 3:
                # All assigned to train
                train_v, val_v, test_v = sorted_views, [], []
            else:
                n_train = max(min_views, int(n_valid * train_ratio))
                n_val = max(min_views, int(n_valid * val_ratio))
                if n_train + n_val > n_valid - min_views:
                    n_val = max(min_views, n_valid - n_train - min_views)

                train_v = sorted_views[:n_train]
                val_v = sorted_views[n_train:n_train + n_val]
                test_v = sorted_views[n_train + n_val:]

            sample_key = str(sample_dir)
            sample_views[sample_key] = {
                "valid": valid_views,
                "train": train_v,
                "val": val_v,
                "test": test_v,
            }

            train_set = set(train_v)
            val_set = set(val_v)
            test_set = set(test_v)

            if not train_set.isdisjoint(val_set):
                issues.append(f"{sample_key}: Train-Val overlap")
            if not train_set.isdisjoint(test_set):
                issues.append(f"{sample_key}: Train-Test overlap")
            if not val_set.isdisjoint(test_set):
                issues.append(f"{sample_key}: Val-Test overlap")

            all_split = train_set | val_set | test_set
            if all_split != set(valid_views):
                issues.append(f"{sample_key}: Split views don't cover all valid views")

            total_views["train"] += len(train_set)
            total_views["val"] += len(val_set)
            total_views["test"] += len(test_set)

    total = sum(total_views.values()) or 1
    print("=== View Split Validation Report ===")
    print(f"Total samples: {len(sample_views)}")
    print(
        f"Total views - Train: {total_views['train']}, "
        f"Val: {total_views['val']}, Test: {total_views['test']}"
    )
    print(
        f"Ratio - Train: {total_views['train'] / total:.2%}, "
        f"Val: {total_views['val'] / total:.2%}, "
        f"Test: {total_views['test'] / total:.2%}"
    )

    if issues:
        print(f"\nFound {len(issues)} issues:")
        for issue in issues[:10]:
            print(f"  - {issue}")
    else:
        print("\nAll checks passed!")

    return len(issues) == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate view-level split")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--split_dir", default="all")
    args = parser.parse_args()

    validate_view_split(args.data_root, args.split_dir)
