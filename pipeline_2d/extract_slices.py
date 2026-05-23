#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Iterable, List

import nibabel as nib
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config


def parse_positions(value: str) -> List[float]:
    positions = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not positions:
        raise argparse.ArgumentTypeError("at least one slice position is required")
    if any(pos <= 0 or pos >= 1 for pos in positions):
        raise argparse.ArgumentTypeError("slice positions must be between 0 and 1, e.g. 0.45,0.50,0.55")
    return positions


def normalize_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(slice_2d, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(arr, [1, 99])
    if high > low:
        arr = np.clip((arr - low) / (high - low), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return (arr * 255.0).astype(np.uint8)


def extract_slice(volume: np.ndarray, axis: str, index: int) -> np.ndarray:
    if axis == "sagittal":
        return volume[index, :, :]
    if axis == "coronal":
        return volume[:, index, :]
    if axis == "axial":
        return volume[:, :, index]
    raise ValueError(f"Unknown axis: {axis}")


def axis_length(volume: np.ndarray, axis: str) -> int:
    if axis == "sagittal":
        return int(volume.shape[0])
    if axis == "coronal":
        return int(volume.shape[1])
    if axis == "axial":
        return int(volume.shape[2])
    raise ValueError(f"Unknown axis: {axis}")


def load_manifest(path: Path) -> List[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract patient-split-safe 2D PNG slices from ADNI NIfTI volumes.")
    parser.add_argument("--split-manifest", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=config.SLICE_DATA_DIR)
    parser.add_argument("--axis", choices=["axial", "coronal", "sagittal"], default=config.SLICE_AXIS)
    parser.add_argument(
        "--positions",
        type=parse_positions,
        default=list(config.SLICE_POSITIONS),
        help="Comma-separated relative slice positions, e.g. 0.40,0.45,0.50,0.55,0.60",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.split_manifest.exists():
        raise FileNotFoundError(f"Split manifest not found: {args.split_manifest}. Run make_split.py first.")

    if args.output_dir.exists() and args.overwrite:
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = load_manifest(args.split_manifest)
    inventory_path = args.output_dir / "slice_inventory.csv"
    output_rows = []

    for row in manifest_rows:
        split = row["split"]
        label = row["label"]
        patient_id = row["patient_id"]
        nii_path = Path(row["path"])

        img = nib.load(str(nii_path))
        volume = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        length = axis_length(volume, args.axis)

        out_dir = args.output_dir / split / label
        out_dir.mkdir(parents=True, exist_ok=True)

        used_indices = []
        for position in args.positions:
            index = int(round((length - 1) * position))
            if index in used_indices:
                continue
            used_indices.append(index)
            slice_2d = extract_slice(volume, args.axis, index)
            slice_2d = np.rot90(normalize_to_uint8(slice_2d))
            filename = f"{patient_id}_{args.axis}_{index:03d}.png"
            output_path = out_dir / filename
            Image.fromarray(slice_2d, mode="L").save(output_path)
            output_rows.append(
                {
                    "split": split,
                    "label": label,
                    "patient_id": patient_id,
                    "source_nii": str(nii_path),
                    "axis": args.axis,
                    "slice_index": index,
                    "relative_position": position,
                    "png_path": str(output_path),
                }
            )

    with inventory_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "label",
                "patient_id",
                "source_nii",
                "axis",
                "slice_index",
                "relative_position",
                "png_path",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved 2D slices to: {args.output_dir}")
    print(f"Saved slice inventory: {inventory_path}")
    for split in ["train", "val", "test"]:
        count = sum(1 for row in output_rows if row["split"] == split)
        print(f"{split:>5}: {count}")


if __name__ == "__main__":
    main()
