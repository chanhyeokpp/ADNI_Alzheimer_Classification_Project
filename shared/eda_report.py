#!/usr/bin/env python3
"""
Create a lightweight EDA report for the cleaned ADNI NIfTI dataset.

Example:
    /Library/Developer/CommandLineTools/usr/bin/python3 eda_report.py
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np

import config


def scan_nifti(data_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for label in ["pMCI", "sMCI"]:
        for path in sorted((data_dir / label).glob("*.nii*")):
            img = nib.load(str(path))
            data = np.asarray(img.dataobj)
            rows.append(
                {
                    "path": str(path),
                    "label": label,
                    "shape": "x".join(str(v) for v in data.shape),
                    "dim_x": data.shape[0],
                    "dim_y": data.shape[1],
                    "dim_z": data.shape[2] if len(data.shape) > 2 else "",
                    "min": float(np.nanmin(data)),
                    "max": float(np.nanmax(data)),
                    "mean": float(np.nanmean(data)),
                    "voxel_spacing": "x".join(f"{v:.4g}" for v in img.header.get_zooms()[:3]),
                }
            )
    return rows


def summarize_numeric(rows: List[Dict[str, object]], key: str) -> Tuple[float, float, float]:
    values = np.array([float(row[key]) for row in rows if row[key] != ""], dtype=np.float32)
    return float(values.min()), float(values.mean()), float(values.max())


def write_report(rows: List[Dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "nifti_inventory.csv"
    md_path = output_dir / "eda_report.md"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "label", "shape", "dim_x", "dim_y", "dim_z", "voxel_spacing", "min", "max", "mean"],
        )
        writer.writeheader()
        writer.writerows(rows)

    label_counts = Counter(str(row["label"]) for row in rows)
    shape_counts = Counter(str(row["shape"]) for row in rows)
    spacing_counts = Counter(str(row["voxel_spacing"]) for row in rows)
    x_min, x_mean, x_max = summarize_numeric(rows, "dim_x")
    y_min, y_mean, y_max = summarize_numeric(rows, "dim_y")
    z_min, z_mean, z_max = summarize_numeric(rows, "dim_z")

    lines = [
        "# ADNI pMCI vs sMCI NIfTI EDA",
        "",
        "## Dataset Summary",
        "",
        f"- Total NIfTI volumes: {len(rows)}",
        f"- pMCI: {label_counts.get('pMCI', 0)}",
        f"- sMCI: {label_counts.get('sMCI', 0)}",
        "",
        "## Volume Shape Summary",
        "",
        f"- X dimension min/mean/max: {x_min:.0f} / {x_mean:.1f} / {x_max:.0f}",
        f"- Y dimension min/mean/max: {y_min:.0f} / {y_mean:.1f} / {y_max:.0f}",
        f"- Z dimension min/mean/max: {z_min:.0f} / {z_mean:.1f} / {z_max:.0f}",
        "",
        "## Most Common Shapes",
        "",
    ]
    for shape, count in shape_counts.most_common(10):
        lines.append(f"- {shape}: {count}")
    lines.extend(["", "## Most Common Voxel Spacing", ""])
    for spacing, count in spacing_counts.most_common(10):
        lines.append(f"- {spacing}: {count}")
    lines.extend(
        [
            "",
            "## Preprocessing Used For Training",
            "",
            "- Load each `.nii` volume with nibabel.",
            "- Apply per-volume min-max intensity normalization.",
            "- Resize every 3D volume to the configured target shape using trilinear interpolation.",
            "- Split patients into stratified train/validation/test sets.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")

    print(f"Saved inventory: {csv_path}")
    print(f"Saved EDA report: {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA files for ADNI NIfTI data.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "eda")
    args = parser.parse_args()

    rows = scan_nifti(args.data_dir)
    if not rows:
        raise RuntimeError(f"No NIfTI files found under {args.data_dir}")
    write_report(rows, args.output_dir)


if __name__ == "__main__":
    main()
