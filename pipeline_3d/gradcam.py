#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    print(
        f"Missing dependency: {exc.name}\n\n"
        "Install required packages first:\n"
        "  /Library/Developer/CommandLineTools/usr/bin/python3 -m pip install torch torchvision torchaudio matplotlib\n",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config
from shared.utils import get_device
from pipeline_3d.data_loader import Custom3DDataset, Sample, parse_shape, patient_id_from_path
from pipeline_3d.model import Medical3DCNN, build_model


class GradCAM3D:
    def __init__(self, model: Medical3DCNN, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(self, volume: torch.Tensor, class_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(volume)
        logits[:, class_index].sum().backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=volume.shape[2:], mode="trilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / torch.clamp(cam.max(), min=1e-8)
        probs = torch.softmax(logits.detach(), dim=1).cpu()[0]
        return cam.detach().cpu(), probs


def normalize_slice(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    arr = arr - arr.min()
    denom = arr.max()
    if denom > 0:
        arr = arr / denom
    return arr


def save_overlay_grid(volume: np.ndarray, cam: np.ndarray, output_path: Path, title: str) -> None:
    d, h, w = volume.shape
    slices: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "Axial": (volume[d // 2, :, :], cam[d // 2, :, :]),
        "Coronal": (volume[:, h // 2, :], cam[:, h // 2, :]),
        "Sagittal": (volume[:, :, w // 2], cam[:, :, w // 2]),
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title)
    for axis, (name, (image_slice, cam_slice)) in zip(axes, slices.items()):
        axis.imshow(np.rot90(normalize_slice(image_slice)), cmap="gray")
        axis.imshow(np.rot90(cam_slice), cmap="jet", alpha=0.40)
        axis.set_title(name)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D Grad-CAM overlays for ADNI pMCI/sMCI model.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    parser.add_argument("--output-dir", type=Path, default=config.GRADCAM_DIR)
    parser.add_argument("--target-class", choices=["sMCI", "pMCI", "predicted"], default="predicted")
    parser.add_argument("--target-shape", type=parse_shape, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input NIfTI not found: {args.input}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    target_shape = args.target_shape or tuple(checkpoint.get("target_shape", config.TARGET_SHAPE))
    base_channels = int(checkpoint.get("base_channels", config.BASE_CHANNELS))
    dropout = float(checkpoint.get("dropout", config.DROPOUT))

    sample = Sample(path=args.input, label=0, patient_id=patient_id_from_path(args.input))
    dataset = Custom3DDataset([sample], target_shape=target_shape, augment=False)
    volume, _ = dataset[0]
    batched = volume.unsqueeze(0).to(device)

    model = build_model(base_channels=base_channels, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target_layer = model.features[-1].block[3]
    gradcam = GradCAM3D(model, target_layer)
    try:
        with torch.enable_grad():
            if args.target_class == "predicted":
                with torch.no_grad():
                    target_idx = int(model(batched).argmax(dim=1).item())
            else:
                target_idx = config.LABEL_TO_INDEX[args.target_class]
            cam, probs = gradcam(batched, target_idx)
    finally:
        gradcam.remove_hooks()

    output_path = args.output_dir / f"{args.input.stem}_gradcam.png"
    title = (
        f"{sample.patient_id} | target={config.INDEX_TO_LABEL[target_idx]} | "
        f"p_sMCI={probs[config.LABEL_TO_INDEX['sMCI']]:.3f}, "
        f"p_pMCI={probs[config.LABEL_TO_INDEX['pMCI']]:.3f}"
    )
    save_overlay_grid(volume.squeeze(0).cpu().numpy(), cam.numpy(), output_path, title)
    print(f"Saved Grad-CAM overlay: {output_path}")


if __name__ == "__main__":
    main()
