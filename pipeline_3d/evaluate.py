#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import torch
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
from pipeline_3d.data_loader import Custom3DDataset, collect_samples, load_split_manifest, make_loader, parse_shape
from pipeline_3d.model import build_model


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


def roc_curve_points(y_true: Sequence[int], y_score: Sequence[float]) -> List[Dict[str, float]]:
    thresholds = sorted(set(y_score), reverse=True)
    if thresholds:
        thresholds = [thresholds[0] + 1e-6] + thresholds + [thresholds[-1] - 1e-6]
    rows: List[Dict[str, float]] = []
    for threshold in thresholds:
        preds = [config.LABEL_TO_INDEX["pMCI"] if score >= threshold else config.LABEL_TO_INDEX["sMCI"] for score in y_score]
        tn, fp, fn, tp = confusion_values(y_true, preds)
        rows.append(
            {
                "threshold": threshold,
                "fpr": fp / max(fp + tn, 1),
                "tpr": tp / max(tp + fn, 1),
            }
        )
    return rows


def confusion_values(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[int, int, int, int]:
    neg = config.LABEL_TO_INDEX["sMCI"]
    pos = config.LABEL_TO_INDEX["pMCI"]
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == neg and p == neg)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == neg and p == pos)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos and p == neg)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos and p == pos)
    return tn, fp, fn, tp


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_score: Sequence[float]) -> Dict[str, object]:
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


def save_confusion_matrix_csv(path: Path, metrics: Dict[str, object]) -> None:
    cm = metrics["confusion_matrix"]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", "pred_sMCI", "pred_pMCI"])
        writer.writerow(["true_sMCI", cm["tn_sMCI_as_sMCI"], cm["fp_sMCI_as_pMCI"]])
        writer.writerow(["true_pMCI", cm["fn_pMCI_as_sMCI"], cm["tp_pMCI_as_pMCI"]])


def save_optional_plots(output_dir: Path, metrics: Dict[str, object], roc_rows: List[Dict[str, float]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipping PNG plots.")
        return

    cm = metrics["confusion_matrix"]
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
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([row["fpr"] for row in roc_rows], [row["tpr"] for row in roc_rows], marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    auc = metrics["roc_auc_pMCI"]
    auc_text = "nan" if isinstance(auc, float) and math.isnan(auc) else f"{auc:.3f}"
    ax.set_title(f"ROC curve (AUC={auc_text})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out test set for ADNI pMCI/sMCI model.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    parser.add_argument("--split-manifest", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=config.EVALUATION_DIR)
    parser.add_argument("--target-shape", type=parse_shape, default=None)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--save-plots", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.split_manifest.exists():
        raise FileNotFoundError(f"Split manifest not found: {args.split_manifest}. Run train.py first.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    target_shape = args.target_shape or tuple(checkpoint.get("target_shape", config.TARGET_SHAPE))
    base_channels = int(checkpoint.get("base_channels", config.BASE_CHANNELS))
    dropout = float(checkpoint.get("dropout", config.DROPOUT))

    samples = collect_samples(args.data_dir)
    _, _, test_idx = load_split_manifest(args.split_manifest, samples)
    dataset = Custom3DDataset(samples, target_shape=target_shape, augment=False)
    test_loader = make_loader(dataset, test_idx, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(base_channels=base_channels, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    y_score: List[float] = []
    prediction_rows: List[Dict[str, object]] = []
    cursor = 0
    with torch.no_grad():
        for volumes, labels in test_loader:
            volumes = volumes.to(device, non_blocking=True)
            probs = torch.softmax(model(volumes), dim=1)
            preds = probs.argmax(dim=1)
            for label, pred, prob in zip(labels, preds.cpu(), probs.cpu()):
                sample = samples[test_idx[cursor]]
                cursor += 1
                true_i = int(label.item())
                pred_i = int(pred.item())
                if true_i not in config.INDEX_TO_LABEL:
                    raise ValueError(f"Invalid label index {true_i} for sample: {sample.path}")
                score = float(prob[config.LABEL_TO_INDEX["pMCI"]].item())
                y_true.append(true_i)
                y_pred.append(pred_i)
                y_score.append(score)
                prediction_rows.append(
                    {
                        "patient_id": sample.patient_id,
                        "path": str(sample.path),
                        "true_label": config.INDEX_TO_LABEL[true_i],
                        "pred_label": config.INDEX_TO_LABEL[pred_i],
                        "p_sMCI": float(prob[config.LABEL_TO_INDEX["sMCI"]].item()),
                        "p_pMCI": score,
                    }
                )

    metrics = binary_metrics(y_true, y_pred, y_score)
    roc_rows = roc_curve_points(y_true, y_score)

    with (args.output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (args.output_dir / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "path", "true_label", "pred_label", "p_sMCI", "p_pMCI"])
        writer.writeheader()
        writer.writerows(prediction_rows)
    with (args.output_dir / "roc_curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "fpr", "tpr"])
        writer.writeheader()
        writer.writerows(roc_rows)
    save_confusion_matrix_csv(args.output_dir / "confusion_matrix.csv", metrics)
    if args.save_plots:
        save_optional_plots(args.output_dir, metrics, roc_rows)

    print(json.dumps(metrics, indent=2))
    print(f"Saved evaluation artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
