"""Train the CAVIC-Net segmentation network from train and validation CSV files."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cavic.data import read_manifest
from cavic.metrics import binary_metrics
from cavic.model import build_network
from cavic.training.amp import exact_zero_key_weight
from cavic.training.cases import VesselDataset, collate_cases, native_crop
from cavic.training.checkpointing import checkpoint_swin, training_forward
from cavic.training.loss import segmentation_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def validate(model, dataset, device):
    """Average over artery and vein, then images within each patient, then patients."""
    model.eval()
    patients = defaultdict(list)
    for index, row in enumerate(dataset.rows):
        image, prior, targets = dataset[index]
        logits = model(image[None].to(device), prior[None].to(device))
        scores = []
        for key in ("artery", "vein"):
            truth = targets[key][0]
            pred = native_crop(logits[key][0, 0].float(), truth.shape)
            hard = torch.sigmoid(pred).cpu() >= 0.5
            scores.append(binary_metrics(hard, truth)["cldice"])
        patients[row["patient_id"]].append(np.mean(scores))
    return float(np.mean([np.mean(values) for values in patients.values()]))


def train_epoch(model, loader, optimizer, scaler, device, offload):
    model.train()
    losses = []
    amp = scaler.is_enabled()
    for images, priors, targets in loader:
        images = images.to(device, non_blocking=True)
        priors = priors.to(device, non_blocking=True)
        if amp:
            # Retry a scaled overflow with the same DropPath masks and BatchNorm state.
            cpu_rng = torch.get_rng_state()
            gpu_rng = torch.cuda.get_rng_state(device)
            buffers = [(buf, buf.clone()) for name, buf in model.named_buffers()
                       if name.endswith(("running_mean", "running_var", "num_batches_tracked"))]
        while True:
            optimizer.zero_grad(set_to_none=True)
            keys = exact_zero_key_weight(model.encoder.swinv2) if amp else nullcontext()
            memory = torch.autograd.graph.save_on_cpu() if offload else nullcontext()
            with keys, memory:
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    if device.type == "cuda":
                        logits = training_forward(model, images, priors)
                    else:
                        logits = model(images, priors)
                loss = segmentation_loss(logits, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite segmentation loss")
                scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            del logits
            if scaler.get_scale() >= scale:
                break
            if scaler.get_scale() < 1 / 64:
                raise FloatingPointError("Repeated FP16 overflow. Retry with --no-amp.")
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng, device)
            for buf, previous in buffers:
                buf.copy_(previous)
        losses.append(loss.item())
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Training CSV with labels and vessel priors")
    parser.add_argument("--val", type=Path, required=True, help="Patient-disjoint validation CSV")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--rlad-weights", type=Path, help="Local RLAD model.safetensors for encoder initialization")
    parser.add_argument("--shared-init", type=Path, help="Optional common initial state for all non-encoder layers")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=1, help="Fold index for shuffling and augmentation seeds")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Train in FP32 instead of CUDA mixed precision")
    parser.add_argument("--offload", action="store_true", help="Store saved CUDA activations in host memory")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.fold) < 1 or args.workers < 0:
        parser.error("epochs, batch-size and fold must be positive, and workers must be nonnegative")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    amp = cuda and not args.no_amp
    train_rows, val_rows = read_manifest(args.train), read_manifest(args.val)
    for row in train_rows + val_rows:
        if not all(row.get(k) for k in ("patient_id", "label_path", "prior_path")):
            parser.error(f"{row['sample_id']}: patient_id, label_path and prior_path are required")
    for field in ("patient_id", "sample_id"):
        if {r[field] for r in train_rows} & {r[field] for r in val_rows}:
            parser.error(f"Training and validation sets share at least one {field}")
    train = VesselDataset(train_rows, augment=True, seed=args.seed, fold=args.fold)
    val = VesselDataset(val_rows)
    weights = args.output / "weights"
    config = {
        "fold": args.fold,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "CosineAnnealingLR",
        "precision": "fp16" if amp else "fp32",
        "initialization": "rlad" if args.rlad_weights else "random",
        "splits": {name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "images": len(rows), "patients": len({r["patient_id"] for r in rows})}
                   for name, path, rows in (("train", args.train, train_rows), ("val", args.val, val_rows))},
    }
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build_network(rlad_weights=args.rlad_weights)
    if args.shared_init:
        # The original folds used one common initialization outside the Swin encoder.
        shared = torch.load(args.shared_init, map_location="cpu", weights_only=True)
        state = {k: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
        state.update((k, v) for k, v in shared.items() if not k.startswith("encoder."))
        model.load_state_dict(state, strict=True)
        del state, shared
    for name, path in (("rlad", args.rlad_weights), ("shared_init", args.shared_init)):
        if path:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            config[name + "_sha256"] = digest.hexdigest()
    model.to(device)
    weights.mkdir(parents=True, exist_ok=False)
    (weights / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if cuda:
        checkpoint_swin(model.encoder.swinv2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128.0)
    best = -1.0
    with (weights / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            train.epoch = epoch
            epoch_seed = args.seed + args.fold * 10000 + epoch
            set_seed(epoch_seed)
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(epoch_seed)).tolist()
            loader = DataLoader(train, batch_size=args.batch_size, sampler=order, num_workers=args.workers,
                                pin_memory=cuda, collate_fn=collate_cases)
            loss = train_epoch(model, loader, optimizer, scaler, device, cuda and args.offload)
            score = validate(model, val, device)
            if score > best:
                best, best_epoch = score, epoch
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "fold": args.fold,
                            "inner_patient_macro_av_cldice": score}, weights / "best.pth")
            record = {"epoch": epoch, "train_loss": loss, "val_av_cldice": score,
                      "best_epoch": best_epoch, "best": best, "lr": scheduler.get_last_lr()[0]}
            line = json.dumps(record)
            print(line, file=history, flush=True)
            print(line, flush=True)
            scheduler.step()


if __name__ == "__main__":
    main()
