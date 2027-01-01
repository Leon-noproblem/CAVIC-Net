"""Fit the crossing head and context classifiers for one trained CAVIC-Net fold."""

import argparse
import json
from pathlib import Path

import torch

from cavic.data import read_manifest
from cavic.fitting import sha256, write_json
from cavic.fitting.context import PIXELS, PIXEL_SEED, fit_classifiers, fit_pixel_probe
from cavic.fitting.crossing import fit_crossing
from cavic.model import CAVICNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Training CSV used by train.py")
    parser.add_argument("--val", type=Path, required=True, help="Validation CSV for crossing checkpoint selection")
    parser.add_argument("--output", type=Path, required=True, help="Run directory containing weights/best.pth")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidates", type=Path, help="Optional training-only crossing coordinate JSON")
    parser.add_argument("--cross-epochs", type=int, default=20)
    parser.add_argument("--pixel-steps", type=int, default=1000)
    args = parser.parse_args()
    if min(args.cross_epochs, args.pixel_steps) < 1:
        parser.error("--cross-epochs and --pixel-steps must be positive")

    weights = args.output / "weights" / "best.pth"
    train_sha, val_sha = sha256(args.train), sha256(args.val)
    config = json.loads((weights.parent / "config.json").read_text(encoding="utf-8"))
    splits = config["splits"]
    if splits["train"]["sha256"] != train_sha or splits["val"]["sha256"] != val_sha:
        parser.error("Supply the same training and validation CSVs used to train the main network")
    train, val = read_manifest(args.train), read_manifest(args.val)
    if any(not r.get("patient_id") or not r.get("label_path") for r in train + val):
        parser.error("Each training and validation row requires patient_id and label_path")
    if {row["patient_id"] for row in train} & {row["patient_id"] for row in val}:
        parser.error("Training and validation patients must be disjoint")

    candidates = None
    if args.candidates:
        table = json.loads(args.candidates.read_text(encoding="utf-8-sig"))
        candidates = table["records"]
        if table["train_sha256"] != train_sha or set(candidates) != {r["sample_id"] for r in train}:
            parser.error("Crossing candidate coordinates belong to another training manifest")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = CAVICNet(weights, device=device)
    out = args.output / "fit"
    out.mkdir(parents=True, exist_ok=True)
    crossing = fit_crossing(model, train, val, out, args.cross_epochs, candidates)
    rows = sorted(train, key=lambda row: row["sample_id"])
    fit_pixel_probe(model, rows, out, args.pixel_steps)
    counts = fit_classifiers(model, rows, out, train_sha)
    filenames = ("cross_head.pth", "post_context.pt", "crossing_model.json",
                 "identity_models.json", "identity_train_lock.json")
    write_json(out / "REFITTED.json", {
        "base_checkpoint_sha256": sha256(weights),
        "train_csv_sha256": train_sha,
        "val_csv_sha256": val_sha,
        "train_images": len(train),
        "train_patients": len({row["patient_id"] for row in train}),
        "crossing_head": crossing,
        "candidate_source": "supplied" if args.candidates else "frozen main network",
        "candidate_sha256": sha256(args.candidates) if args.candidates else None,
        "pixels_per_image": PIXELS,
        "pixel_seed": PIXEL_SEED,
        "pixel_steps": args.pixel_steps,
        **counts,
        "files": {name: sha256(out / name) for name in filenames},
    })
    print(f"Saved fitted modules to {out}")


if __name__ == "__main__":
    main()
