#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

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
from pipeline_2d.data_loader import build_eval_transform
from pipeline_2d.model import build_resnet18_2d


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single PNG slice inference with the 2D ResNet model.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH_2D)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input image not found: {args.input}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = args.image_size or int(checkpoint.get("image_size", config.IMAGE_SIZE_2D))
    dropout = float(checkpoint.get("dropout", config.DROPOUT_2D))
    pretrained = bool(checkpoint.get("pretrained", config.PRETRAINED_2D)) and not args.no_pretrained

    transform = build_eval_transform(image_size)
    image = Image.open(args.input).convert("L")
    tensor = transform(image).unsqueeze(0).to(device)

    model = build_resnet18_2d(pretrained=pretrained, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).cpu()[0]
        pred_idx = int(probs.argmax().item())

    print(
        json.dumps(
            {
                "input": str(args.input),
                "predicted_label": config.INDEX_TO_LABEL[pred_idx],
                "probabilities": {name: float(probs[idx].item()) for idx, name in config.INDEX_TO_LABEL.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
