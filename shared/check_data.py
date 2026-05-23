#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib

import config


def patient_id_from_path(path: Path) -> str:
    stem = path.name
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]
    parts = stem.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:3])
    return stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Check ADNI pMCI/sMCI NIfTI dataset structure.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()

    data_dir = args.data_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    unexpected_dirs = [p.name for p in data_dir.iterdir() if p.is_dir() and p.name not in config.CLASS_NAMES]
    if unexpected_dirs:
        print(f"Unexpected class folders: {unexpected_dirs}")

    samples = []
    for class_name in config.CLASS_NAMES:
        class_dir = data_dir / class_name
        if class_dir.exists():
            for path in sorted(class_dir.glob("*.nii*")):
                samples.append((path, class_name, patient_id_from_path(path)))

    patient_counts = Counter(patient_id for _, _, patient_id in samples)
    duplicate_patients = [pid for pid, count in patient_counts.items() if count > 1]

    print("Dataset check")
    print(f"- data_dir: {data_dir}")
    print(f"- total NIfTI files: {len(samples)}")
    print(f"- unique patients: {len(patient_counts)}")
    for class_name in config.CLASS_NAMES:
        class_dir = data_dir / class_name
        nii_count = len(list(class_dir.glob("*.nii*"))) if class_dir.exists() else 0
        print(f"- {class_name}: {nii_count}")
        if not class_dir.exists():
            print(f"  Missing folder: {class_dir}")
        elif nii_count == 0:
            print(f"  Empty folder: {class_dir}")

    if duplicate_patients:
        print(f"- duplicate patient IDs: {len(duplicate_patients)}")
        print("  " + ", ".join(duplicate_patients[:20]))
    else:
        print("- duplicate patient IDs: 0")

    print("- sample volume shapes:")
    for path, _, _ in samples[:5]:
        img = nib.load(str(path))
        print(f"  {path.name}: {img.shape}, spacing={img.header.get_zooms()[:3]}")

    if unexpected_dirs or duplicate_patients:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
