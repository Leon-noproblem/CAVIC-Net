"""Cache native-grid vessel priors and write a CSV for training or inference."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from cavic.data import read_manifest
from cavic.priors import DEFAULT_PRIOR, PRIOR_CHOICES, VesselPrior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.lower, choices=DEFAULT_PRIOR)
    parser.add_argument("--manifest", required=True, type=Path, help="Input image CSV")
    parser.add_argument("--output", required=True, type=Path, help="Cache directory for .npy files and manifest.csv")
    parser.add_argument("--prior", default="auto", choices=PRIOR_CHOICES, type=str.lower,
                        help="auto uses SLOctolyzer for internal and RAVIR, SkelCon DRIVE for IOSTAR")
    parser.add_argument("--slo-root", type=Path, help="SLOctolyzer checkout with weights/slosegmenter_weights.pth")
    parser.add_argument("--skelcon-weights", type=Path, help="Path to SkelCon-main/onnx/drive.onnx")
    parser.add_argument("--device", default="cpu", help="SLOctolyzer device (RAVIR and SkelCon use CPU)")
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    model = VesselPrior(args.dataset, args.prior, device=args.device,
                        slo_root=args.slo_root, skelcon_weights=args.skelcon_weights)
    if model.name == "sloctolyzer" and model.device == "cpu":
        import torch
        torch.set_num_threads(1)
    print(f"Dataset: {args.dataset}, vessel prior: {model.name}, images: {len(rows)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        sample_id = row["sample_id"]
        target = args.output / f"{sample_id}.npy"
        with Image.open(row["image_path"]) as image:
            prior = model.predict(image)
        with target.open("xb") as stream:
            np.save(stream, prior, allow_pickle=False)
        row["prior_path"] = target.name
        print(f"[{i}/{len(rows)}] {target}", flush=True)

    manifest = args.output / "manifest.csv"
    with manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Cached manifest: {manifest}")


if __name__ == "__main__":
    main()
