"""Supervised fitting on frozen CAVIC-Net features."""

import hashlib
import json

import numpy as np
import torch

from cavic.model import MEAN, STD


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def frozen_forward(model, raw, prior):
    """Keep the first head activations and the final A/V logits separately."""
    h, w = raw.shape
    top, left = (1024 - h) // 2, (1024 - w) // 2
    border = ((top, 1024 - h - top), (left, 1024 - w - left))
    image = torch.from_numpy(np.pad(raw, border, mode="edge")).float()
    image = (image[None] / 255 - MEAN) / STD
    vessel = torch.from_numpy(np.pad(prior, border, mode="edge"))[None, None]
    model.captures.clear()
    model.a0l.clear()
    model.v0l.clear()
    output = model.net(image[None].to(model.device), vessel.to(model.device))
    feature, a0, v0 = model.captures[0], model.a0l[0], model.v0l[0]
    model.captures.clear()
    model.a0l.clear()
    model.v0l.clear()
    return output, feature, a0, v0
