from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config


def build_train_transform(image_size: int = config.IMAGE_SIZE_2D):
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(degrees=5),
            transforms.RandomHorizontalFlip(p=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.97, 1.03)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_eval_transform(image_size: int = config.IMAGE_SIZE_2D):
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


class SliceImageDataset(Dataset):
    def __init__(self, root: Path, transform) -> None:
        self.root = root
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        for class_name in config.CLASS_NAMES:
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
            label = config.LABEL_TO_INDEX[class_name]
            for path in sorted(class_dir.glob("*.png")):
                self.samples.append((str(path), label))
        if not self.samples:
            raise RuntimeError(f"No PNG slices found under {root}")
        self.classes = list(config.CLASS_NAMES)
        self.class_to_idx = dict(config.LABEL_TO_INDEX)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = Image.open(path).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_2d_datasets(data_dir: Path = config.SLICE_DATA_DIR, image_size: int = config.IMAGE_SIZE_2D):
    train_dataset = SliceImageDataset(data_dir / "train", transform=build_train_transform(image_size))
    val_dataset = SliceImageDataset(data_dir / "val", transform=build_eval_transform(image_size))
    test_dataset = SliceImageDataset(data_dir / "test", transform=build_eval_transform(image_size))
    return train_dataset, val_dataset, test_dataset


def get_2d_dataloaders(
    data_dir: Path = config.SLICE_DATA_DIR,
    image_size: int = config.IMAGE_SIZE_2D,
    batch_size: int = config.BATCH_SIZE_2D,
    num_workers: int = config.NUM_WORKERS,
    weighted_sampling: bool = False,
):
    train_dataset, val_dataset, test_dataset = get_2d_datasets(data_dir, image_size)
    sampler = None
    if weighted_sampling:
        counts = torch.zeros(config.NUM_CLASSES, dtype=torch.float32)
        for _, label in train_dataset.samples:
            counts[label] += 1.0
        class_sample_weights = counts.sum() / torch.clamp(counts, min=1.0)
        sample_weights = [float(class_sample_weights[label]) for _, label in train_dataset.samples]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset
