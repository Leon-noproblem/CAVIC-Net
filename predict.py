"""Run one fitted CAVIC-Net checkpoint on a manifest or a single native SLO image."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from cavic.data import read_manifest
from cavic.model import CAVICNet
from cavic.priors import VesselPrior, DEFAULT_PRIOR, PRIOR_CHOICES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="CSV containing sample_id and image_path")
    group.add_argument("--input", type=Path, help="Single original image")
    parser.add_argument("--run", type=Path, required=True, help="Directory with weights/best.pth and fit/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset", type=str.lower, choices=DEFAULT_PRIOR, default="internal")
    parser.add_argument("--prior", type=str.lower, choices=(*PRIOR_CHOICES, "cached"), default="auto",
                        help="Use cached only when the CSV already points to .npy probabilities")
    parser.add_argument("--slo-root", type=Path)
    parser.add_argument("--skelcon-weights", type=Path)
    args = parser.parse_args()
    samples = read_manifest(args.manifest) if args.manifest else [
        {"sample_id": args.input.stem, "image_path": args.input}
    ]
    backend = None
    if args.prior == "cached":
        if not all(row.get("prior_path") for row in samples):
            parser.error("--prior cached requires a manifest with a prior_path for every image")
    else:
        backend = VesselPrior(args.dataset, args.prior, device=args.device, slo_root=args.slo_root,
                              skelcon_weights=args.skelcon_weights)
    name = backend.name if backend else "cached"
    print(f"dataset={args.dataset} prior={name}")
    model = CAVICNet(args.run / "weights/best.pth", args.run / "fit", args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for row in samples:
        with Image.open(row["image_path"]) as image:
            prior = backend.predict(image) if backend else np.load(row["prior_path"], allow_pickle=False)
            result = model.predict(np.asarray(image.convert("L")), prior)
        masks = {key: np.asarray(result[key]) >= 0.5 for key in ("artery", "vein", "crossing", "optic_disc")}
        target = args.output / (row["sample_id"] + ".npz")
        with target.open("xb") as out:
            np.savez_compressed(out, **masks, prior_model=name, dataset=args.dataset)
        print(target, flush=True)


if __name__ == "__main__":
    main()
