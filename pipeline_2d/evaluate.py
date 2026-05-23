#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import torch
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


def patient_id_from_png(path: Path) -> str:
    parts = path.stem.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else path.stem


def confusion_values(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[int, int, int, int]:
    neg = config.LABEL_TO_INDEX["sMCI"]
    pos = config.LABEL_TO_INDEX["pMCI"]
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == neg and p == neg)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == neg and p == pos)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos and p == neg)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos and p == pos)
    return tn, fp, fn, tp


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    positives = [score for label, score in zip(y_true, y_score) if label == config.LABEL_TO_INDEX["pMCI"]]
    negatives = [score for label, score in zip(y_true, y_score) if label == config.LABEL_TO_INDEX["sMCI"]]
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def metrics(y_true: Sequence[int], y_pred: Sequence[int], y_score: Sequence[float]) -> Dict[str, object]:
    tn, fp, fn, tp = confusion_values(y_true, y_pred)
    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": accuracy,
        "precision_pMCI": precision,
        "recall_sensitivity_pMCI": recall,
        "specificity_sMCI": specificity,
        "f1_pMCI": f1,
        "roc_auc_pMCI": roc_auc(y_true, y_score),
        "confusion_matrix": {
            "tn_sMCI_as_sMCI": tn,
            "fp_sMCI_as_pMCI": fp,
            "fn_pMCI_as_sMCI": fn,
            "tp_pMCI_as_pMCI": tp,
        },
    }


def save_plots(output_dir: Path, metric_dict: Dict[str, object], prefix: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    cm = metric_dict["confusion_matrix"]
    matrix = [
        [cm["tn_sMCI_as_sMCI"], cm["fp_sMCI_as_pMCI"]],
        [cm["fn_pMCI_as_sMCI"], cm["tp_pMCI_as_pMCI"]],
    ]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["pred sMCI", "pred pMCI"])
    ax.set_yticks([0, 1], labels=["true sMCI", "true pMCI"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_confusion_csv(output_dir: Path, metric_dict: Dict[str, object], prefix: str) -> None:
    cm = metric_dict["confusion_matrix"]
    with (output_dir / f"{prefix}_confusion_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", "pred_sMCI", "pred_pMCI"])
        writer.writerow(["true_sMCI", cm["tn_sMCI_as_sMCI"], cm["fp_sMCI_as_pMCI"]])
        writer.writerow(["true_pMCI", cm["fn_pMCI_as_sMCI"], cm["tp_pMCI_as_pMCI"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2D ResNet18 ADNI slice model.")
    parser.add_argument("--data-dir", type=Path, default=config.SLICE_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH_2D)
    parser.add_argument("--output-dir", type=Path, default=config.EVALUATION_DIR_2D)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE_2D)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--save-plots", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = args.image_size or int(checkpoint.get("image_size", config.IMAGE_SIZE_2D))
    dropout = float(checkpoint.get("dropout", config.DROPOUT_2D))
    pretrained = bool(checkpoint.get("pretrained", config.PRETRAINED_2D)) and not args.no_pretrained

    _, _, test_loader, _, _, test_dataset = get_2d_dataloaders(
        data_dir=args.data_dir,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = build_resnet18_2d(pretrained=pretrained, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    slice_rows: List[Dict[str, object]] = []
    slice_true: List[int] = []
    slice_pred: List[int] = []
    slice_score: List[float] = []
    cursor = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            probs = torch.softmax(model(images), dim=1).cpu()
            preds = probs.argmax(dim=1)
            for label, pred, prob in zip(labels, preds.cpu(), probs):
                path, _ = test_dataset.samples[cursor]
                cursor += 1
                true_i = int(label.item())
                pred_i = int(pred.item())
                if true_i not in config.INDEX_TO_LABEL:
                    raise ValueError(f"Invalid label index {true_i} for sample: {path}")
                p_pmci = float(prob[config.LABEL_TO_INDEX["pMCI"]].item())
                slice_true.append(true_i)
                slice_pred.append(pred_i)
                slice_score.append(p_pmci)
                slice_rows.append(
                    {
                        "patient_id": patient_id_from_png(Path(path)),
                        "path": path,
                        "true_label": config.INDEX_TO_LABEL[true_i],
                        "pred_label": config.INDEX_TO_LABEL[pred_i],
                        "p_sMCI": float(prob[config.LABEL_TO_INDEX["sMCI"]].item()),
                        "p_pMCI": p_pmci,
                    }
                )

    patient_groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in slice_rows:
        patient_groups[str(row["patient_id"])].append(row)

    patient_rows: List[Dict[str, object]] = []
    patient_true: List[int] = []
    patient_pred: List[int] = []
    patient_score: List[float] = []
    for patient_id, rows in sorted(patient_groups.items()):
        true_label = str(rows[0]["true_label"])
        p_pmci = float(sum(float(row["p_pMCI"]) for row in rows) / len(rows))
        p_smci = float(sum(float(row["p_sMCI"]) for row in rows) / len(rows))
        pred_label = "pMCI" if p_pmci >= p_smci else "sMCI"
        true_i = config.LABEL_TO_INDEX[true_label]
        pred_i = config.LABEL_TO_INDEX[pred_label]
        patient_true.append(true_i)
        patient_pred.append(pred_i)
        patient_score.append(p_pmci)
        patient_rows.append(
            {
                "patient_id": patient_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "p_sMCI_mean": p_smci,
                "p_pMCI_mean": p_pmci,
                "num_slices": len(rows),
            }
        )

    slice_metrics = metrics(slice_true, slice_pred, slice_score)
    patient_metrics = metrics(patient_true, patient_pred, patient_score)

    with (args.output_dir / "metrics_2d.json").open("w") as f:
        json.dump({"slice_level": slice_metrics, "patient_level": patient_metrics}, f, indent=2)
    with (args.output_dir / "slice_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "path", "true_label", "pred_label", "p_sMCI", "p_pMCI"])
        writer.writeheader()
        writer.writerows(slice_rows)
    with (args.output_dir / "patient_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["patient_id", "true_label", "pred_label", "p_sMCI_mean", "p_pMCI_mean", "num_slices"],
        )
        writer.writeheader()
        writer.writerows(patient_rows)
    save_confusion_csv(args.output_dir, slice_metrics, "slice_level")
    save_confusion_csv(args.output_dir, patient_metrics, "patient_level")
    if args.save_plots:
        save_plots(args.output_dir, slice_metrics, "slice_level")
        save_plots(args.output_dir, patient_metrics, "patient_level")

    print(json.dumps({"slice_level": slice_metrics, "patient_level": patient_metrics}, indent=2))
    print(f"Saved 2D evaluation artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
