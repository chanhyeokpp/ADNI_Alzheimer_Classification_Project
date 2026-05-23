#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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


def collect_rows(data_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for class_name in config.CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for path in sorted(class_dir.glob("*.nii*")):
            rows.append(
                {
                    "patient_id": patient_id_from_path(path),
                    "path": str(path),
                    "label": class_name,
                }
            )
    if not rows:
        raise RuntimeError(f"No NIfTI files found under {data_dir}")
    return rows


def stratified_patient_split(
    rows: Sequence[Dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Dict[str, str]]]:
    patient_to_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    patient_to_label: Dict[str, str] = {}
    for row in rows:
        patient_id = row["patient_id"]
        patient_to_rows[patient_id].append(dict(row))
        if patient_id in patient_to_label and patient_to_label[patient_id] != row["label"]:
            raise ValueError(f"Patient appears in more than one label: {patient_id}")
        patient_to_label[patient_id] = row["label"]

    label_to_patients: Dict[str, List[str]] = defaultdict(list)
    for patient_id, label in patient_to_label.items():
        label_to_patients[label].append(patient_id)

    rng = random.Random(seed)
    split_rows = {"train": [], "val": [], "test": []}
    for label in config.CLASS_NAMES:
        patient_ids = label_to_patients[label]
        rng.shuffle(patient_ids)
        n_total = len(patient_ids)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        n_train = min(n_train, n_total)
        n_val = min(n_val, n_total - n_train)

        assignments = {
            "train": patient_ids[:n_train],
            "val": patient_ids[n_train : n_train + n_val],
            "test": patient_ids[n_train + n_val :],
        }
        for split, split_patients in assignments.items():
            for patient_id in split_patients:
                for row in patient_to_rows[patient_id]:
                    row = dict(row)
                    row["split"] = split
                    split_rows[split].append(row)

    for split in split_rows:
        rng.shuffle(split_rows[split])
    return split_rows


def write_manifest(path: Path, split_rows: Dict[str, List[Dict[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "patient_id", "path", "label"])
        writer.writeheader()
        for split in ["train", "val", "test"]:
            writer.writerows(split_rows[split])


def print_summary(split_rows: Dict[str, List[Dict[str, str]]]) -> None:
    for split in ["train", "val", "test"]:
        counts = {label: 0 for label in config.CLASS_NAMES}
        for row in split_rows[split]:
            counts[row["label"]] += 1
        print(f"{split:>5}: {len(split_rows[split]):3d} | {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create patient-level stratified train/val/test split manifest.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--output", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--train-ratio", type=float, default=config.TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=config.VAL_RATIO)
    args = parser.parse_args()

    rows = collect_rows(args.data_dir)
    split_rows = stratified_patient_split(rows, args.train_ratio, args.val_ratio, args.seed)
    write_manifest(args.output, split_rows)
    print(f"Saved split manifest: {args.output}")
    print_summary(split_rows)


if __name__ == "__main__":
    main()
