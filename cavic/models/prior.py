"""Small multi-scale encoder for continuous vessel probabilities."""

from __future__ import annotations

import torch
import torch.nn as nn


def block(inputs: int, outputs: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class VesselPriorEncoder(nn.Module):
    """B,1,H,W -> four BCHW prior features at strides 4,8,16,32."""

    widths = (16, 32, 64, 128)

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(1, 16, 2), block(16, 16, 2))
        self.stage2 = block(16, 32, 2)
        self.stage3 = block(32, 64, 2)
        self.stage4 = block(64, 128, 2)

    def forward(self, probability: torch.Tensor) -> list[torch.Tensor]:
        assert probability.ndim == 4 and probability.shape[1] == 1
        f1 = self.stem(probability)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]
