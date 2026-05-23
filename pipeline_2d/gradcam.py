#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

try:
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    print(
        f"Missing dependency: {exc.name}. Install with: python3 -m pip install torch torchvision matplotlib",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config
from shared.utils import get_device
from pipeline_2d.data_loader import build_eval_transform
from pipeline_2d.model import build_resnet18_2d, get_gradcam_target_layer


class GradCAM2D:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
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

    def __call__(self, image: torch.Tensor, class_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        logits[:, class_index].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / torch.clamp(cam.max(), min=1e-8)
        probs = torch.softmax(logits.detach(), dim=1).cpu()[0]
        return cam.detach().cpu(), probs


def save_overlay(input_path: Path, cam: np.ndarray, output_path: Path, title: str) -> None:
    image = Image.open(input_path).convert("L").resize((cam.shape[1], cam.shape[0]))
    image_np = np.asarray(image, dtype=np.float32) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title)
    axes[0].imshow(image_np, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(image_np, cmap="gray")
    axes[2].imshow(cam, cmap="jet", alpha=0.40)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for one extracted 2D ADNI slice.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH_2D)
    parser.add_argument("--output-dir", type=Path, default=config.GRADCAM_DIR_2D)
    parser.add_argument("--target-class", choices=["sMCI", "pMCI", "predicted"], default="predicted")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input image not found: {args.input}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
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

    gradcam = GradCAM2D(model, get_gradcam_target_layer(model))
    try:
        with torch.enable_grad():
            if args.target_class == "predicted":
                with torch.no_grad():
                    target_idx = int(model(tensor).argmax(dim=1).item())
            else:
                target_idx = config.LABEL_TO_INDEX[args.target_class]
            cam, probs = gradcam(tensor, target_idx)
    finally:
        gradcam.remove_hooks()

    output_path = args.output_dir / f"{args.input.stem}_gradcam_2d.png"
    title = (
        f"target={config.INDEX_TO_LABEL[target_idx]} | "
        f"p_sMCI={probs[config.LABEL_TO_INDEX['sMCI']]:.3f}, "
        f"p_pMCI={probs[config.LABEL_TO_INDEX['pMCI']]:.3f}"
    )
    save_overlay(args.input, cam.numpy(), output_path, title)
    print(f"Saved 2D Grad-CAM overlay: {output_path}")


if __name__ == "__main__":
    main()
