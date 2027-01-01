"""Paired augmentation on the native grid, before symmetric edge padding."""

import hashlib
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

from cavic.data import load_case
from cavic.model import MEAN, STD


class VesselDataset(Dataset):
    def __init__(self, rows, augment=False, seed=42, fold=1):
        self.rows = rows
        self.augment = augment
        self.seed = seed
        self.fold = fold
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw, prior, label = load_case(row)
        h, w = raw.shape
        if self.augment:
            tag = f"{self.seed}/{self.fold}/{self.epoch}/{row['sample_id']}"
            rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big"))
            image, label, prior = map(Image.fromarray, (raw, label, prior))
            if rng.random() < 0.5:
                image, label, prior = map(ImageOps.mirror, (image, label, prior))
            if rng.random() < 0.5:
                image, label, prior = map(ImageOps.flip, (image, label, prior))
            if rng.random() < 0.5:
                angle = rng.uniform(-10, 10)
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
                label = label.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
                prior = prior.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))
            if rng.random() < 0.15:
                image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 0.6)))
            raw, label, prior = map(np.asarray, (image, label, prior))

        top, left = (1024 - h) // 2, (1024 - w) // 2
        border = ((top, 1024 - h - top), (left, 1024 - w - left))
        image = torch.from_numpy(np.pad(raw, border, mode="edge")).float()
        image = (image[None] / 255 - MEAN) / STD
        prior = torch.from_numpy(np.pad(prior, border, mode="edge"))[None]
        targets = {
            "artery": np.isin(label, (1, 3)),
            "vein": np.isin(label, (2, 3)),
            "optic_disc": label == 4,
            "crossing": label == 3,
        }
        if self.augment:
            targets["skeleton"] = skeletonize(targets["artery"] | targets["vein"])
        targets = {k: torch.from_numpy(mask)[None] for k, mask in targets.items()}
        return image, prior, targets


def collate_cases(samples):
    """Stack padded inputs, retaining native-size targets for each image."""
    images, priors, targets = zip(*samples)
    return torch.stack(images), torch.stack(priors), targets


def native_crop(tensor, shape):
    h, w = shape
    top = (tensor.shape[-2] - h) // 2
    left = (tensor.shape[-1] - w) // 2
    return tensor[..., top:top + h, left:left + w]
