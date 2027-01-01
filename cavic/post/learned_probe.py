import numpy as np
import torch
from scipy.ndimage import uniform_filter


def targets(label):
    # Four A/V states: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1).
    # Label 4 is OD; in A/V channels it has target (0,0).
    if not np.isin(label, [0, 1, 2, 3, 4]).all():
        raise ValueError("unexpected label")
    return np.where(label == 4, 0, label).astype(np.int64)


def features(a, v, prior, crossing, od, ids, skeleton):
    """Prediction-only features, no label or raw GT data."""
    ids = np.asarray(ids)
    valid = ids >= 0
    seed = np.asarray(skeleton, bool) & valid
    n = int(ids.max()) + 1
    ca, cv = np.zeros(a.shape, np.float32), np.zeros(a.shape, np.float32)
    if n:
        count = np.bincount(ids[seed], minlength=n)
        ma = np.bincount(ids[seed], weights=a[seed], minlength=n) / np.maximum(count, 1)
        mv = np.bincount(ids[seed], weights=v[seed], minlength=n) / np.maximum(count, 1)
        ca[valid], cv[valid] = ma[ids[valid]], mv[ids[valid]]
    return np.stack(
        [
            a,
            v,
            prior,
            crossing,
            od,
            uniform_filter(a, size=3),
            uniform_filter(v, size=3),
            uniform_filter(a, size=7),
            uniform_filter(v, size=7),
            ca,
            cv,
            valid.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)


def joint_residual(a, v, residual):
    """Independent baseline joint probabilities with trainable residual logits."""
    base = torch.stack(((1 - a) * (1 - v), a * (1 - v), (1 - a) * v, a * v), dim=-1)
    weight = torch.exp(residual - residual.amax(dim=-1, keepdim=True))
    q = base * weight
    return q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
