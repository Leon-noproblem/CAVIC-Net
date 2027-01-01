import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PATCH = 96


class OldHeadBranch(nn.Module):
    def __init__(self, original_head):
        super().__init__()
        self.head = copy.deepcopy(original_head)
        for p in self.parameters():
            p.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # Original running statistics stay fixed, including the copied head.
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def forward(self, features):
        return self.head(features.detach())


def crop_tensor(x, centers, size=PATCH, offset=(12, 12)):
    """Crop a feature map around native (row, column) centers after edge padding."""
    r = size // 2
    padded = F.pad(x, (r, r, r, r), mode="replicate")
    return torch.stack(
        [
            padded[
                :,
                int(y) + offset[0] : int(y) + offset[0] + size,
                int(xx) + offset[1] : int(xx) + offset[1] + size,
            ]
            for y, xx in centers
        ]
    )


def crop_label(x, centers, size=PATCH):
    """No resize/interpolation. Return native labels and valid-pixel loss mask."""
    r = size // 2
    p = np.pad(x, r, mode="constant")
    v = np.pad(np.ones(x.shape, bool), r, mode="constant")
    return (
        np.stack([p[int(y) : int(y) + size, int(xx) : int(xx) + size] for y, xx in centers]),
        np.stack([v[int(y) : int(y) + size, int(xx) : int(xx) + size] for y, xx in centers]),
    )


def region_loss(logit, target, valid):
    valid = valid.float()
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(
        logit, target, reduction="none", pos_weight=logit.new_tensor(10.0)
    )
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    p = logit.sigmoid() * valid
    g = target * valid
    dice = 1 - (2 * (p * g).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + g.sum((1, 2, 3)) + 1)
    return bce + dice.mean()
