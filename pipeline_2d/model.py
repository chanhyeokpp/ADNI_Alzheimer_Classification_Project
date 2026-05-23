from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config


def build_resnet18_2d(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = config.PRETRAINED_2D,
    dropout: float = config.DROPOUT_2D,
) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    return model.layer4[-1].conv2
