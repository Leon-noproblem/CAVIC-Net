"""Read native grayscale images, continuous vessel priors and optional raster labels."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image


def read_manifest(path):
    """Resolve file names relative to a CSV. Only images and unique sample IDs are mandatory."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    identifiers = set()
    for row in rows:
        sid = row["sample_id"]
        if not sid or sid in (".", "..") or "/" in sid or "\\" in sid or sid in identifiers:
            raise ValueError(f"Invalid or duplicate sample_id: {sid!r}")
        identifiers.add(sid)
        if not row.get("image_path"):
            raise ValueError(f"{sid}: an image_path is required")
        for key in ("image_path", "label_path", "prior_path"):
            if row.get(key):
                row[key] = str((path.parent / row[key]).resolve())
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def load_case(row):
    """Return uint8 grayscale, float32 vessel probability, and optional class indices."""
    with Image.open(row["image_path"]) as image:
        raw = np.array(image.convert("L"))
    if any(d > 1024 or d % 2 for d in raw.shape):
        raise ValueError(f"{row['sample_id']}: image dimensions must be even and at most 1024")
    if not row.get("prior_path"):
        raise ValueError("Run prepare_priors.py first or provide prior_path in the manifest.")
    prior = np.asarray(np.load(row["prior_path"], allow_pickle=False), dtype=np.float32)
    if prior.shape != raw.shape or not np.isfinite(prior).all() or prior.min() < 0 or prior.max() > 1:
        raise ValueError(f"{row['sample_id']}: expected a matching H x W vessel probability in [0, 1]")
    label = None
    if row.get("label_path"):
        with Image.open(row["label_path"]) as image:
            label = np.array(image)
        if label.shape != raw.shape or not np.isin(label, (0, 1, 2, 3, 4)).all():
            raise ValueError(f"{row['sample_id']}: expected a matching 2D label map with class IDs 0-4")
        label = label.astype(np.uint8, copy=False)
    return raw, prior, label
