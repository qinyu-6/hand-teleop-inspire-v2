#!/usr/bin/env python3
"""Check ReJSHand FreiHAND dataset layout, path lists, and per-image JSON annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_DATA_DIR = Path("/home/ljl/project/hand_teleop_rejshand/datasets/rejshand_freihand")
TRAIN_REQUIRED_KEYS = ("xyz", "K", "vertices")
EVAL_REQUIRED_KEYS = ("K", "uv", "xyz", "vertices")


def check_split(
    data_dir: Path,
    list_filename: str,
    required_keys: tuple[str, ...],
    sample_json_check: int,
) -> bool:
    """Validate a dataset split JSON list, image files, and companion JSON files."""
    list_path = data_dir / list_filename
    if not list_path.is_file():
        print(f"[MISSING] {list_path}")
        return False

    try:
        with list_path.open("r", encoding="utf-8") as f:
            image_paths = json.load(f)
    except Exception as exc:
        print(f"[ERROR] Failed to parse {list_path}: {exc}")
        return False

    if not isinstance(image_paths, list):
        print(f"[ERROR] {list_path} must contain a JSON list of image paths.")
        return False

    print(f"[OK] {list_path}: {len(image_paths)} entries")
    if not image_paths:
        print(f"[WARN] {list_path} is empty.")
        return False

    missing_imgs = []
    missing_jsons = []
    bad_keys = []
    non_local_prefix = 0

    for idx, raw_path in enumerate(image_paths):
        img_path = Path(raw_path)
        if not str(img_path).startswith(str(data_dir)):
            non_local_prefix += 1

        if not img_path.is_file():
            missing_imgs.append(raw_path)
            continue

        json_path = Path(str(img_path).replace(".jpg", ".json"))
        if not json_path.is_file():
            missing_jsons.append(str(json_path))
            continue

        if sample_json_check < 0 or idx < sample_json_check:
            try:
                with json_path.open("r", encoding="utf-8") as jf:
                    ann = json.load(jf)
                missing_k = [k for k in required_keys if k not in ann]
                if missing_k:
                    bad_keys.append((str(json_path), missing_k))
            except Exception as exc:
                bad_keys.append((str(json_path), [f"parse_error: {exc}"]))

    if non_local_prefix:
        print(
            f"  [WARN] {non_local_prefix}/{len(image_paths)} paths do not start with {data_dir} "
            f"(e.g. {image_paths[0]})."
        )
    if missing_imgs:
        print(f"  [MISSING] {len(missing_imgs)} image files missing. First: {missing_imgs[0]}")
    else:
        print(f"  [OK] All {len(image_paths)} image files exist.")

    if missing_jsons:
        print(f"  [MISSING] {len(missing_jsons)} companion .json files missing. First: {missing_jsons[0]}")
    elif not missing_imgs:
        print(f"  [OK] All {len(image_paths)} companion .json files exist.")

    if bad_keys:
        print(f"  [ERROR] {len(bad_keys)} companion .json files failed key check. First: {bad_keys[0]}")
    elif not missing_imgs and not missing_jsons:
        checked = len(image_paths) if sample_json_check < 0 else min(len(image_paths), sample_json_check)
        print(f"  [OK] Checked {checked} companion .json files for keys {required_keys}.")

    return not (missing_imgs or missing_jsons or bad_keys)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check ReJSHand FreiHAND dataset files.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to rejshand_freihand directory",
    )
    parser.add_argument(
        "--sample-json-check",
        type=int,
        default=20,
        help="Number of companion JSON files per split to parse and validate (-1 for all).",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir.expanduser().resolve()
    print(f"Checking dataset directory: {data_dir}")
    if not data_dir.exists():
        print(f"[MISSING] Directory does not exist: {data_dir}")
        return 1

    zips = sorted(p.name for p in data_dir.glob("*.zip"))
    print(f"Zip archives found: {zips if zips else 'None'}")

    train_ok = check_split(data_dir, "train.json", TRAIN_REQUIRED_KEYS, args.sample_json_check)
    eval_ok = check_split(data_dir, "eval.json", EVAL_REQUIRED_KEYS, args.sample_json_check)

    return 0 if (train_ok and eval_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
