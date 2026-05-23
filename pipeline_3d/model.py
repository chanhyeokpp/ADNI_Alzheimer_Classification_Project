from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared import config


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout3d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Medical3DCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        base_channels: int = config.BASE_CHANNELS,
        dropout: float = config.DROPOUT,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock3D(1, base_channels, dropout=0.05),
            ConvBlock3D(base_channels, base_channels * 2, dropout=0.10),
            ConvBlock3D(base_channels * 2, base_channels * 4, dropout=0.15),
            ConvBlock3D(base_channels * 4, base_channels * 8, dropout=0.20),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 8, base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(base_channels * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(
    num_classes: int = config.NUM_CLASSES,
    base_channels: int = config.BASE_CHANNELS,
    dropout: float = config.DROPOUT,
) -> Medical3DCNN:
    return Medical3DCNN(num_classes=num_classes, base_channels=base_channels, dropout=dropout)
