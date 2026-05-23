from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    patient_id: str


def parse_shape(value: str) -> Tuple[int, int, int]:
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 3:
        raise ValueError("target shape must look like 128,128,128 or 128x128x128")
    shape = tuple(int(part.strip()) for part in parts)
    if any(dim <= 0 for dim in shape):
        raise ValueError("target shape dimensions must be positive")
    return shape  # type: ignore[return-value]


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


def collect_samples(data_dir: Path = config.DATA_DIR) -> List[Sample]:
    samples: List[Sample] = []
    for class_name in config.CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        label = config.LABEL_TO_INDEX[class_name]
        for path in sorted(class_dir.glob("*.nii*")):
            samples.append(Sample(path=path, label=label, patient_id=patient_id_from_path(path)))
    if not samples:
        raise RuntimeError(f"No NIfTI files found under {data_dir}")
    return samples


def stratified_patient_split(
    samples: Sequence[Sample],
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.SEED,
) -> Tuple[List[int], List[int], List[int]]:
    patient_to_indices: Dict[str, List[int]] = {}
    patient_to_label: Dict[str, int] = {}
    for idx, sample in enumerate(samples):
        patient_to_indices.setdefault(sample.patient_id, []).append(idx)
        if sample.patient_id in patient_to_label and patient_to_label[sample.patient_id] != sample.label:
            raise ValueError(f"Patient {sample.patient_id} appears in more than one class.")
        patient_to_label[sample.patient_id] = sample.label

    label_to_patients: Dict[int, List[str]] = {}
    for patient_id, label in patient_to_label.items():
        label_to_patients.setdefault(label, []).append(patient_id)

    rng = random.Random(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for _, patient_ids in sorted(label_to_patients.items()):
        rng.shuffle(patient_ids)
        n_total = len(patient_ids)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        n_train = min(n_train, n_total)
        n_val = min(n_val, n_total - n_train)

        split_patients = {
            "train": patient_ids[:n_train],
            "val": patient_ids[n_train : n_train + n_val],
            "test": patient_ids[n_train + n_val :],
        }
        for patient_id in split_patients["train"]:
            train_idx.extend(patient_to_indices[patient_id])
        for patient_id in split_patients["val"]:
            val_idx.extend(patient_to_indices[patient_id])
        for patient_id in split_patients["test"]:
            test_idx.extend(patient_to_indices[patient_id])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def class_counts(samples: Sequence[Sample], indices: Sequence[int]) -> Dict[str, int]:
    counts = {name: 0 for name in config.CLASS_NAMES}
    for idx in indices:
        counts[config.INDEX_TO_LABEL[samples[idx].label]] += 1
    return counts


def write_split_manifest(path: Path, samples: Sequence[Sample], splits: Dict[str, Sequence[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "patient_id", "path", "label"])
        writer.writeheader()
        for split_name, indices in splits.items():
            for idx in indices:
                sample = samples[idx]
                writer.writerow(
                    {
                        "split": split_name,
                        "patient_id": sample.patient_id,
                        "path": str(sample.path),
                        "label": config.INDEX_TO_LABEL[sample.label],
                    }
                )


def load_split_manifest(path: Path, samples: Sequence[Sample]) -> Tuple[List[int], List[int], List[int]]:
    path_to_index = {str(sample.path): idx for idx, sample in enumerate(samples)}
    splits = {"train": [], "val": [], "test": []}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split not in splits:
                raise ValueError(f"Unknown split in manifest: {split}")
            splits[split].append(path_to_index[row["path"]])
    return splits["train"], splits["val"], splits["test"]


def ensure_split_manifest(
    samples: Sequence[Sample],
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    seed: int = config.SEED,
    overwrite: bool = False,
) -> Tuple[List[int], List[int], List[int]]:
    if manifest_path.exists() and not overwrite:
        return load_split_manifest(manifest_path, samples)

    train_idx, val_idx, test_idx = stratified_patient_split(samples, seed=seed)
    write_split_manifest(
        manifest_path,
        samples,
        {"train": train_idx, "val": val_idx, "test": test_idx},
    )
    return train_idx, val_idx, test_idx


class Custom3DDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        target_shape: Tuple[int, int, int] = config.TARGET_SHAPE,
        augment: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.target_shape = target_shape
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        volume = self.load_preprocess_volume(sample.path)
        if self.augment:
            volume = weak_3d_augmentation(volume)
        label = torch.tensor(sample.label, dtype=torch.long)
        return volume, label

    def load_preprocess_volume(self, path: Path) -> torch.Tensor:
        nii = nib.load(str(path))
        data = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        min_value = float(data.min())
        max_value = float(data.max())
        if max_value > min_value:
            data = (data - min_value) / (max_value - min_value)
        else:
            data = np.zeros_like(data, dtype=np.float32)

        volume = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)
        volume = F.interpolate(volume, size=self.target_shape, mode="trilinear", align_corners=False)
        return volume.squeeze(0).contiguous()


def weak_3d_augmentation(volume: torch.Tensor) -> torch.Tensor:
    if not config.USE_AUGMENTATION:
        return volume

    if config.FLIP_PROBABILITY > 0 and random.random() < config.FLIP_PROBABILITY:
        dim = random.choice([1, 2, 3])
        volume = torch.flip(volume, dims=[dim])

    scale = random.uniform(*config.INTENSITY_SCALE_RANGE)
    shift = random.uniform(*config.INTENSITY_SHIFT_RANGE)
    volume = torch.clamp(volume * scale + shift, 0.0, 1.0)

    if config.GAUSSIAN_NOISE_STD > 0:
        volume = torch.clamp(volume + torch.randn_like(volume) * config.GAUSSIAN_NOISE_STD, 0.0, 1.0)

    if config.MAX_TRANSLATION_VOXELS > 0:
        volume = random_translate_3d(volume, config.MAX_TRANSLATION_VOXELS)

    return volume


def random_translate_3d(volume: torch.Tensor, max_voxels: int) -> torch.Tensor:
    shifts = [random.randint(-max_voxels, max_voxels) for _ in range(3)]
    if shifts == [0, 0, 0]:
        return volume

    _, d, h, w = volume.shape
    pad = max_voxels
    padded = F.pad(volume, (pad, pad, pad, pad, pad, pad), mode="constant", value=0.0)
    z0 = pad + shifts[0]
    y0 = pad + shifts[1]
    x0 = pad + shifts[2]
    return padded[:, z0 : z0 + d, y0 : y0 + h, x0 : x0 + w]


def make_loader(
    dataset: Dataset,
    indices: Sequence[int],
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = False,
    num_workers: int = config.NUM_WORKERS,
) -> DataLoader:
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_dataloaders(
    data_dir: Path = config.DATA_DIR,
    target_shape: Tuple[int, int, int] = config.TARGET_SHAPE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
    overwrite_split: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[Sample], Tuple[List[int], List[int], List[int]]]:
    samples = collect_samples(data_dir)
    train_idx, val_idx, test_idx = ensure_split_manifest(samples, seed=seed, overwrite=overwrite_split)

    train_dataset = Custom3DDataset(samples, target_shape=target_shape, augment=True)
    eval_dataset = Custom3DDataset(samples, target_shape=target_shape, augment=False)

    train_loader = make_loader(train_dataset, train_idx, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = make_loader(eval_dataset, val_idx, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = make_loader(eval_dataset, test_idx, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, samples, (train_idx, val_idx, test_idx)
