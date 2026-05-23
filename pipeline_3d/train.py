#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:
    print(
        "Missing dependency: torch\n\n"
        "Install PyTorch first:\n"
        "  /Library/Developer/CommandLineTools/usr/bin/python3 -m pip install torch torchvision torchaudio\n",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config
from shared.utils import get_device
from pipeline_3d.data_loader import class_counts, get_dataloaders, parse_shape
from pipeline_3d.model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_class_weights(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    counts = np.bincount(np.array(labels, dtype=np.int64), minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).sum().item())


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float, int]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0.0
    total_items = 0
    skipped_batches = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for volumes, labels in loader:
            labels_cpu = labels
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(volumes)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                skipped_batches += 1
                if is_train:
                    optimizer.zero_grad(set_to_none=True)
                continue

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_size = labels_cpu.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += accuracy_from_logits(logits.detach().cpu(), labels_cpu)
            total_items += batch_size

    return total_loss / max(total_items, 1), total_correct / max(total_items, 1), skipped_batches


def save_history_csv(path: Path, history: List[Dict[str, float]]) -> None:
    if not history:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a 3D CNN to predict pMCI vs sMCI from baseline MCI NIfTI MRI."
    )
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--target-shape", type=parse_shape, default=config.TARGET_SHAPE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--base-channels", type=int, default=config.BASE_CHANNELS)
    parser.add_argument("--dropout", type=float, default=config.DROPOUT)
    parser.add_argument("--overwrite-split", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, samples, splits = get_dataloaders(
        data_dir=args.data_dir,
        target_shape=args.target_shape,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        overwrite_split=args.overwrite_split,
    )
    train_idx, val_idx, test_idx = splits

    print(f"Task: baseline MCI MRI -> future progression label (sMCI vs pMCI)")
    print(f"Found {len(samples)} baseline NIfTI volumes in {args.data_dir}")
    for split_name, indices in {"train": train_idx, "val": val_idx, "test": test_idx}.items():
        print(f"{split_name:>5}: {len(indices):3d} | {class_counts(samples, indices)}")
    print(f"Split manifest: {config.SPLIT_MANIFEST_PATH}")

    device = get_device()
    print(f"Using device: {device}")

    model = build_model(
        num_classes=config.NUM_CLASSES,
        base_channels=args.base_channels,
        dropout=args.dropout,
    ).to(device)

    train_labels = [samples[idx].label for idx in train_idx]
    class_weights = make_class_weights(train_labels, device) if config.USE_CLASS_WEIGHTS else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_model_path = args.output_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc, train_skipped = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, val_skipped = run_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "train_skipped_batches": train_skipped,
            "val_skipped_batches": val_skipped,
            "seconds": elapsed,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"skipped {train_skipped}/{val_skipped} | "
            f"{elapsed:.1f}s"
        )

        improved = val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "class_names": config.CLASS_NAMES,
                    "target_shape": args.target_shape,
                    "base_channels": args.base_channels,
                    "dropout": args.dropout,
                    "task": "baseline_mci_to_pmci_smci",
                },
                best_model_path,
            )
            print(f"  saved best model -> {best_model_path}")

    with (args.output_dir / "history.json").open("w") as f:
        json.dump(history, f, indent=2)
    save_history_csv(args.output_dir / "history.csv", history)

    run_config = {
        "task": "Use baseline MCI MRI only to predict future pMCI vs sMCI progression.",
        "data_dir": str(args.data_dir),
        "target_shape": args.target_shape,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": config.OPTIMIZER,
        "base_channels": args.base_channels,
        "dropout": args.dropout,
        "augmentation_train_only": config.USE_AUGMENTATION,
        "class_weights": config.USE_CLASS_WEIGHTS,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "split_counts": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "split_class_counts": {
            "train": class_counts(samples, train_idx),
            "val": class_counts(samples, val_idx),
            "test": class_counts(samples, test_idx),
        },
    }
    with (args.output_dir / "run_config.json").open("w") as f:
        json.dump(run_config, f, indent=2)

    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Training artifacts written to: {args.output_dir}")
    print("Run evaluate.py after training to measure held-out test performance.")


if __name__ == "__main__":
    main()
