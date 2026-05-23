#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from pipeline_3d.data_loader import Custom3DDataset, Sample, parse_shape, patient_id_from_path
from pipeline_3d.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-patient ADNI NIfTI inference.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    parser.add_argument("--target-shape", type=parse_shape, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input NIfTI not found: {args.input}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    target_shape = args.target_shape or tuple(checkpoint.get("target_shape", config.TARGET_SHAPE))
    base_channels = int(checkpoint.get("base_channels", config.BASE_CHANNELS))
    dropout = float(checkpoint.get("dropout", config.DROPOUT))

    sample = Sample(path=args.input, label=0, patient_id=patient_id_from_path(args.input))
    dataset = Custom3DDataset([sample], target_shape=target_shape, augment=False)
    volume, _ = dataset[0]

    model = build_model(base_channels=base_channels, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(volume.unsqueeze(0).to(device)), dim=1).cpu()[0]
        pred_idx = int(probs.argmax().item())

    result = {
        "patient_id": sample.patient_id,
        "input": str(args.input),
        "predicted_label": config.INDEX_TO_LABEL[pred_idx],
        "probabilities": {name: float(probs[idx].item()) for idx, name in config.INDEX_TO_LABEL.items()},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
