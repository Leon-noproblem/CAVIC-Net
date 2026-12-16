"""Supervision of native-resolution masks, vessel skeletons and refinement steps."""

import torch
import torch.nn.functional as functional

from .cases import native_crop


def binary_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                     smooth: float = 1.0) -> torch.Tensor:
    probability = torch.sigmoid(logits.float())
    truth = target.float()
    dims = (1, 2, 3)
    numerator = 2 * (probability * truth).sum(dims) + smooth
    denominator = probability.sum(dims) + truth.sum(dims) + smooth
    return (1.0 - numerator / denominator).mean()


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    h = -functional.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    w = -functional.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(h, w)


def _soft_dilate(x: torch.Tensor) -> torch.Tensor:
    return functional.max_pool2d(x, 3, stride=1, padding=1)


def _soft_skeleton(x: torch.Tensor, iterations: int) -> torch.Tensor:
    skeleton = functional.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iterations - 1):
        x = _soft_erode(x)
        delta = functional.relu(x - _soft_dilate(_soft_erode(x)))
        skeleton = skeleton + functional.relu(delta - skeleton * delta)
    return skeleton


def soft_cldice_loss(logits: torch.Tensor, target: torch.Tensor,
                     size: int = 384, iterations: int = 10) -> torch.Tensor:
    """Differentiable clDice at a fixed training resolution; no thresholding."""
    probability = torch.sigmoid(logits.float())
    truth = target.float()
    if probability.shape[-2:] != (size, size):
        probability = functional.interpolate(
            probability, size=(size, size), mode="bilinear", align_corners=False)
        truth = functional.interpolate(truth, size=(size, size), mode="nearest")
    predicted_skeleton = _soft_skeleton(probability, iterations)
    true_skeleton = _soft_skeleton(truth, iterations)
    dims = (1, 2, 3)
    eps = 1e-6
    tprec = ((predicted_skeleton * truth).sum(dims) + eps) / (
        predicted_skeleton.sum(dims) + eps)
    tsens = ((true_skeleton * probability).sum(dims) + eps) / (
        true_skeleton.sum(dims) + eps)
    return (1 - (2 * tprec * tsens + eps) / (tprec + tsens + eps)).mean()


def segmentation_loss(logits, targets):
    """Average each image's objective over its original field of view."""
    losses = []
    for index, masks in enumerate(targets):
        shape = masks["artery"].shape[-2:]
        truth = {key: value[None].to(logits["artery"].device, dtype=torch.float32)
                 for key, value in masks.items()}

        def crop(x):
            return native_crop(x[index:index + 1], shape).float()

        def head_loss(x, key):
            prediction = crop(x)
            return (functional.binary_cross_entropy_with_logits(prediction, truth[key])
                    + binary_dice_loss(prediction, truth[key]))

        loss = sum(head_loss(logits[key], key) for key in ("artery", "vein", "optic_disc"))
        skeleton = head_loss(logits["skeleton"], "skeleton")
        skeleton = skeleton + 0.1 * soft_cldice_loss(crop(logits["skeleton"]), truth["skeleton"])
        loss = loss + 0.2 * skeleton

        # The two recurrent predictions receive weights of 1/3 and 2/3.
        steps = logits["refinement_logits"]
        denominator = sum(range(1, len(steps) + 1))
        refinement = sum(
            (i / denominator) * sum(head_loss(step[k], k) for k in ("artery", "vein"))
            for i, step in enumerate(steps, 1)
        )
        loss = loss + 0.5 * refinement + 0.5 * head_loss(logits["crossing"], "crossing")
        overlap = torch.sigmoid(crop(logits["artery"])) * torch.sigmoid(crop(logits["vein"]))
        losses.append(loss + 0.1 * (overlap * (1 - truth["crossing"])).mean())
    return torch.stack(losses).mean()
