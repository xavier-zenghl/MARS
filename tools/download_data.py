"""Download PartNet-Mobility dataset from SAPIEN for MARS experiments.

Usage:
    export SAPIEN_ACCESS_TOKEN="your_token_here"
    python tools/download_data.py --output_dir data/partnet_mobility

    # Or pass token directly
    python tools/download_data.py --token YOUR_TOKEN --output_dir data/partnet_mobility

    # Download specific categories only
    python tools/download_data.py --categories Door,Laptop,Microwave
"""

import argparse
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

SAPIEN_DOWNLOAD_URL = (
    "https://sapien.ucsd.edu/api/download/compressed/{model_id}.zip?token={token}"
)
MODEL_IDS_PATH = Path(__file__).parent / "model_ids.json"


def load_model_ids(categories=None):
    """Load model IDs from the mapping file, optionally filtered by categories."""
    with open(MODEL_IDS_PATH) as f:
        all_ids = json.load(f)

    if categories:
        missing = [c for c in categories if c not in all_ids]
        if missing:
            available = ", ".join(sorted(all_ids.keys()))
            raise ValueError(
                f"Unknown categories: {', '.join(missing)}. "
                f"Available: {available}"
            )
        return {c: all_ids[c] for c in categories}

    return all_ids


def download_model(model_id, category, token, output_dir, max_retries=3):
    """Download and extract a single model. Returns (model_id, success, message)."""
    cat_dir = os.path.join(output_dir, category)
    model_dir = os.path.join(cat_dir, str(model_id))
    urdf_path = os.path.join(model_dir, "mobility.urdf")

    # Skip if already downloaded
    if os.path.isfile(urdf_path):
        return model_id, True, "skipped (already exists)"

    os.makedirs(cat_dir, exist_ok=True)
    url = SAPIEN_DOWNLOAD_URL.format(model_id=model_id, token=token)

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, timeout=120)
            if resp.status_code == 401:
                return model_id, False, "authentication failed (invalid token)"
            if resp.status_code == 404:
                return model_id, False, "model not found on server"
            resp.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(cat_dir)

            if os.path.isfile(urdf_path):
                return model_id, True, "downloaded"
            else:
                return model_id, True, "downloaded (no mobility.urdf found)"

        except (requests.RequestException, zipfile.BadZipFile) as e:
            if attempt == max_retries:
                return model_id, False, f"failed after {max_retries} attempts: {e}"

    return model_id, False, "unknown error"


def main():
    parser = argparse.ArgumentParser(
        description="Download PartNet-Mobility dataset from SAPIEN"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="SAPIEN access token (or set SAPIEN_ACCESS_TOKEN env var)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/partnet_mobility",
        help="Output directory (default: data/partnet_mobility)",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated categories to download (default: all)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel download threads (default: 4)",
    )
    args = parser.parse_args()

    # Resolve token
    token = args.token or os.environ.get("SAPIEN_ACCESS_TOKEN")
    if not token:
        parser.error(
            "SAPIEN access token required. "
            "Use --token or set SAPIEN_ACCESS_TOKEN environment variable.\n"
            "Register at https://sapien.ucsd.edu/ to obtain a token."
        )

    # Parse categories
    categories = None
    if args.categories:
        categories = [c.strip() for c in args.categories.split(",")]

    # Load model IDs and build (model_id, category) pairs
    model_ids_by_cat = load_model_ids(categories)
    model_tasks = []
    for cat, ids in model_ids_by_cat.items():
        for mid in ids:
            model_tasks.append((mid, cat))

    total = len(model_tasks)
    cat_summary = ", ".join(f"{c}({len(ids)})" for c, ids in model_ids_by_cat.items())
    print(f"Downloading {total} models across {len(model_ids_by_cat)} categories")
    print(f"Categories: {cat_summary}")
    print(f"Output: {args.output_dir}")
    print(f"Workers: {args.workers}")
    print()

    os.makedirs(args.output_dir, exist_ok=True)

    # Download with thread pool
    failed = []
    skipped = 0
    downloaded = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_model, mid, cat, token, args.output_dir): mid
            for mid, cat in model_tasks
        }

        with tqdm(total=total, desc="Downloading", unit="model") as pbar:
            for future in as_completed(futures):
                model_id, success, message = future.result()
                if success:
                    if "skipped" in message:
                        skipped += 1
                    else:
                        downloaded += 1
                else:
                    failed.append((model_id, message))
                    tqdm.write(f"  FAILED {model_id}: {message}")
                pbar.update(1)

    # Summary
    print()
    print(f"Done! Downloaded: {downloaded}, Skipped: {skipped}, Failed: {len(failed)}")

    if failed:
        print(f"\nFailed models ({len(failed)}):")
        for model_id, message in failed:
            print(f"  {model_id}: {message}")


if __name__ == "__main__":
    main()
