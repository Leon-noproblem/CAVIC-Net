"""Evaluate one test set, optionally repeated across independently fitted checkpoints."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cavic.data import read_manifest
from cavic.metrics import binary_metrics, instance_stats


def evaluate(rows, directories):
    """Average images within patient, patients within fold, then folds. Pool crossing counts."""
    fold_scores = []
    total = np.zeros(3, dtype=np.int64)
    for directory in directories:
        patients = defaultdict(list)
        for row in rows:
            with Image.open(row["label_path"]) as label_image:
                labels = np.asarray(label_image)
            if labels.ndim != 2 or not np.isin(labels, [0, 1, 2, 3, 4]).all():
                raise ValueError(f"{row['sample_id']}: expected a 2D label map containing class IDs 0-4")
            with np.load(directory / (row["sample_id"] + ".npz"), allow_pickle=False) as masks:
                pred = {key: masks[key].astype(bool) for key in ("artery", "vein", "crossing")}
            if any(mask.shape != labels.shape for mask in pred.values()):
                raise ValueError(f"{row['sample_id']}: prediction and label sizes differ")
            scores = []
            for key, code in (("artery", 1), ("vein", 2)):
                truth = np.isin(labels, (code, 3))
                m = binary_metrics(torch.from_numpy(pred[key]), torch.from_numpy(truth))
                scores.append([m["dice"], m["cldice"]])
            patients[row["patient_id"]].append(np.mean(scores, axis=0))
            counts, _, _, _ = instance_stats(labels == 3, pred["crossing"])
            total += [counts["instance_tp"], counts["instance_fp"], counts["instance_fn"]]
        fold_scores.append(np.mean([np.mean(values, axis=0) for values in patients.values()], axis=0))

    dice, cldice = np.mean(fold_scores, axis=0)
    tp, fp, fn = map(int, total)
    return dict(images=len(rows), patients=len(patients), checkpoints=len(directories),
                av_dice=float(dice), av_cldice=float(cldice), tp=tp, fp=fp, fn=fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    if any(not r.get("patient_id") or not r.get("label_path") for r in rows):
        parser.error("Patient-averaged evaluation needs patient_id and label_path for each image")
    if len({p.resolve() for p in args.predictions}) != len(args.predictions):
        parser.error("Provide one distinct prediction directory per checkpoint")
    print(json.dumps(evaluate(rows, args.predictions), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
