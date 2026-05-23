#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:
    print("Missing dependency: torch/torchvision. Install with: python3 -m pip install torch torchvision", file=sys.stderr)
    raise SystemExit(1) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config
from shared.utils import get_device
from pipeline_2d.data_loader import get_2d_dataloaders
from pipeline_2d.model import build_resnet18_2d


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_counts(dataset) -> Dict[str, int]:
    counts = {name: 0 for name in config.CLASS_NAMES}
    for _, label in dataset.samples:
        counts[config.INDEX_TO_LABEL[label]] += 1
    return counts


def class_weights(dataset, device: torch.device, pmci_multiplier: float = 1.0) -> torch.Tensor:
    counts = np.zeros(config.NUM_CLASSES, dtype=np.float32)
    for _, label in dataset.samples:
        counts[label] += 1.0
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    weights[config.LABEL_TO_INDEX["pMCI"]] *= pmci_multiplier
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer: Optional[torch.optim.Optimizer] = None) -> Tuple[float, float, int]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    skipped_batches = 0
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            labels_cpu = labels
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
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
            total_correct += int((logits.argmax(dim=1).detach().cpu() == labels_cpu).sum().item())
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
    parser = argparse.ArgumentParser(description="Train 2D ResNet18 on extracted ADNI MRI slices.")
    parser.add_argument("--data-dir", type=Path, default=config.SLICE_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS_2D)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE_2D)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE_2D)
    parser.add_argument("--lr", type=float, default=config.STABLE_LEARNING_RATE_2D)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY_2D)
    parser.add_argument("--dropout", type=float, default=config.DROPOUT_2D)
    parser.add_argument("--pmci-weight-multiplier", type=float, default=config.PMCI_WEIGHT_MULTIPLIER_2D)
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, train_dataset, val_dataset, test_dataset = get_2d_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        weighted_sampling=args.weighted_sampler,
    )

    print("Task: baseline MCI MRI slices -> future progression label (sMCI vs pMCI)")
    print(f"2D slice data: {args.data_dir}")
    print(f"train: {len(train_dataset):4d} | {class_counts(train_dataset)}")
    print(f"  val: {len(val_dataset):4d} | {class_counts(val_dataset)}")
    print(f" test: {len(test_dataset):4d} | {class_counts(test_dataset)}")
    print(f"Learning rate: {args.lr}")
    print(f"pMCI loss-weight multiplier: {args.pmci_weight_multiplier}")
    print(f"Weighted sampler: {args.weighted_sampler}")

    device = get_device()
    print(f"Using device: {device}")

    model = build_resnet18_2d(pretrained=not args.no_pretrained, dropout=args.dropout).to(device)
    loss_weights = class_weights(train_dataset, device, pmci_multiplier=args.pmci_weight_multiplier)
    print(
        "CrossEntropyLoss weights: "
        + ", ".join(f"{config.INDEX_TO_LABEL[i]}={float(w.detach().cpu()):.3f}" for i, w in enumerate(loss_weights))
    )
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []
    checkpoint_path = args.output_dir / "best_model_2d.pth"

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
                    "image_size": args.image_size,
                    "dropout": args.dropout,
                    "pretrained": not args.no_pretrained,
                    "learning_rate": args.lr,
                    "pmci_weight_multiplier": args.pmci_weight_multiplier,
                    "weighted_sampler": args.weighted_sampler,
                    "task": "baseline_mci_slice_to_pmci_smci",
                },
                checkpoint_path,
            )
            print(f"  saved best model -> {checkpoint_path}")

    with (args.output_dir / "history_2d.json").open("w") as f:
        json.dump(history, f, indent=2)
    save_history_csv(args.output_dir / "history_2d.csv", history)
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"2D training artifacts written to: {args.output_dir}")


if __name__ == "__main__":
    main()
