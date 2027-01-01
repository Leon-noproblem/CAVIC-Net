"""Per-image binary metrics and clDice from explicitly thresholded predictions."""

from __future__ import annotations

import numpy as np
import torch
from skimage.morphology import skeletonize


def binary_metrics(
    probability: torch.Tensor, target: torch.Tensor, threshold: float = 0.5
) -> dict[str, float]:
    """One H,W probability and binary target -> Dice, IoU, sensitivity, precision, clDice."""
    prediction = np.asarray(
        probability.detach().float().cpu().numpy() >= threshold, dtype=bool
    ).squeeze()
    truth = np.asarray(target.detach().float().cpu().numpy() > 0.5, dtype=bool).squeeze()
    if prediction.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("Expected matching 2D arrays")
    tp = int(np.logical_and(prediction, truth).sum())
    fp = int(np.logical_and(prediction, ~truth).sum())
    fn = int(np.logical_and(~prediction, truth).sum())
    tn = int(np.logical_and(~prediction, ~truth).sum())
    dice = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn)
    sensitivity = 1.0 if (tp + fn) == 0 else tp / (tp + fn)
    precision = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
    specificity = 1.0 if (tn + fp) == 0 else tn / (tn + fp)
    pred_skeleton = skeletonize(prediction)
    gt_skeleton = skeletonize(truth)
    pred_length = int(pred_skeleton.sum())
    gt_length = int(gt_skeleton.sum())
    topology_precision = (
        1.0
        if pred_length == 0 and not truth.any()
        else 0.0
        if pred_length == 0
        else float(np.logical_and(pred_skeleton, truth).sum()) / pred_length
    )
    topology_sensitivity = (
        1.0
        if gt_length == 0 and not prediction.any()
        else 0.0
        if gt_length == 0
        else float(np.logical_and(gt_skeleton, prediction).sum()) / gt_length
    )
    cldice = (
        0.0
        if topology_precision + topology_sensitivity == 0
        else 2 * topology_precision * topology_sensitivity / (topology_precision + topology_sensitivity)
    )
    return {
        "dice": dice,
        "f1": dice,
        "iou": iou,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "cldice": cldice,
    }


from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

E = np.ones((3, 3), np.uint8)


def instance_stats(gt, pred):
    gl, ng = ndi.label(gt, E)
    pl, np_ = ndi.label(pred, E)
    edges = (
        np.unique(np.stack((gl[gt & pred], pl[gt & pred]), axis=1), axis=0)
        if np.any(gt & pred)
        else np.empty((0, 2), int)
    )
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0] - 1, edges[:, 1] - 1)), shape=(ng, np_))
    match = maximum_bipartite_matching(graph, perm_type="column") if ng and np_ else np.full(ng, -1)
    tp = int((match >= 0).sum())
    precision = tp / np_ if np_ else 0.0
    recall = tp / ng if ng else 0.0
    out = {
        "instance_tp": tp,
        "instance_fp": np_ - tp,
        "instance_fn": ng - tp,
        "instance_precision": precision,
        "instance_recall": recall,
        "instance_f1": 2 * tp / (ng + np_) if ng + np_ else 1.0,
    }
    return out, gl, pl, match
