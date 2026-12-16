"""Fit the independent crossing head on frozen full-resolution activations."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cavic.data import load_case
from cavic.metrics import instance_stats
from cavic.models.crossing_branch import crop_label, crop_tensor, region_loss
from cavic.training.cases import native_crop

from . import frozen_forward
from .candidates import training_centers


SEED = 20261022


@torch.inference_mode()
def cache_features(model, rows, folder, split, candidates=None):
    """Store one FP32 map per image. Only training labels supply crop coordinates."""
    items = []
    for index, row in enumerate(rows):
        raw, prior, label = load_case(row)
        output, z, _, _ = frozen_forward(model, raw, prior)
        path = folder / f"{split}_{index}.npy"
        buffer = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tuple(z.shape[1:]))
        torch.from_numpy(buffer).copy_(z[0])
        del buffer, z
        centers = []
        if split == "train":
            if candidates is None:
                prob = native_crop(output["crossing"].sigmoid()[0, 0], label.shape)
                centers = training_centers(label, prob.cpu().numpy(), SEED + index)
            else:
                entries = candidates[row["sample_id"]]["training_candidates"]
                centers = [(entry["y"], entry["x"]) for entry in entries]
            if not centers:
                raise ValueError(f"{row['sample_id']}: no crossing training crops")
        items.append((path, label == 3, centers))
        print(f"Cached {split} crossing features {index + 1}/{len(rows)}", flush=True)
    return items


@torch.inference_mode()
def validation_f1(head, items, device):
    """Pool one-to-one instance counts across validation images."""
    tp = fp = fn = 0
    head.eval()
    for path, truth, _ in items:
        feature = torch.from_numpy(np.load(path, mmap_mode="c"))
        prob = head(feature[None].to(device)).sigmoid()[0, 0]
        prediction = native_crop(prob, truth.shape).cpu().numpy() >= 0.5
        stats = instance_stats(truth, prediction)[0]
        tp += stats["instance_tp"]
        fp += stats["instance_fp"]
        fn += stats["instance_fn"]
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def fit_crossing(model, train, val, out, epochs, candidates=None):
    """Start from the base head and select the earliest epoch maximizing validation F1."""
    device, head = model.device, model.head
    head.head.load_state_dict(model.net.crossing_head.state_dict())
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-4)
    best_f1 = -1.0
    with TemporaryDirectory(prefix="features_", dir=out) as folder:
        samples = cache_features(model, train, Path(folder), "train", candidates)
        validation = cache_features(model, val, Path(folder), "val")
        torch.manual_seed(SEED)
        for epoch in range(1, epochs + 1):
            head.train()  # The copied batch-normalization statistics remain fixed.
            for index in np.random.default_rng(SEED + epoch).permutation(len(samples)):
                path, truth, centers = samples[index]
                feature = torch.from_numpy(np.load(path, mmap_mode="c"))
                offset = tuple((1024 - size) // 2 for size in truth.shape)
                optimizer.zero_grad(set_to_none=True)
                for i in range(0, len(centers), 32):
                    batch = centers[i:i + 32]
                    target, valid = crop_label(truth, batch)
                    target = torch.from_numpy(target[:, None]).float().to(device)
                    valid = torch.from_numpy(valid[:, None]).float().to(device)
                    # A one-pixel context border gives the 3 x 3 head a valid 96 x 96 crop.
                    crops = crop_tensor(feature, batch, size=98, offset=offset)
                    logits = head(crops.to(device))[..., 1:-1, 1:-1]
                    loss = region_loss(logits, target, valid)
                    (loss * (len(batch) / len(centers))).backward()
                del feature
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()

            f1 = validation_f1(head, validation, device)
            if f1 > best_f1:
                best_epoch, best_f1 = epoch, f1
                state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
                torch.save({"model_state": state}, out / "cross_head.pth")
            print(f"Crossing epoch {epoch}/{epochs}  validation F1 {f1:.6f}", flush=True)

    saved = torch.load(out / "cross_head.pth", map_location="cpu", weights_only=True)
    head.load_state_dict(saved["model_state"])
    head.eval().requires_grad_(False)
    return {"epochs": epochs, "selected_epoch": best_epoch, "validation_f1": best_f1}
