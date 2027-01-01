"""Fit the pixel classifier, crossing rescorer and segment identity models."""

import numpy as np
import torch
from scipy import ndimage as ndi

from cavic.data import load_case
from cavic.post import coverage_eval_fast, detector_rescore, inference_crossing_adaptive
from cavic.post import inference_identity, learned_feature_probe as pixel
from cavic.post import learned_probe, segment_identity_probe as identity
from cavic.metrics import instance_stats
from cavic.training.cases import native_crop

from . import frozen_forward, sha256, write_json


PIXEL_SEED = 20261102
PIXELS = 4096
PROPOSAL_THRESHOLD = 0.2
DECISION_THRESHOLD = 0.5
RIDGE = 10.0


@torch.inference_mode()
def context_features(model, raw, prior):
    """Reproduce the inference descriptors before applying the pixel classifier."""
    output, z, a0, v0 = frozen_forward(model, raw, prior)

    def probability(logits):
        return native_crop(logits.sigmoid()[0, 0], raw.shape).cpu().numpy()

    crossing = probability(model.head(z))
    initial_a, initial_v = probability(a0), probability(v0)
    a, v, od = (probability(output[key]) for key in ("artery", "vein", "optic_disc"))
    decoder = native_crop(z[0, :32], raw.shape).float().cpu().numpy()
    zeros = np.zeros_like(prior)
    vessel, skeleton, ids, n, protected = coverage_eval_fast.predicted_geometry(
        prior, zeros, zeros, crossing, od
    )
    attached = np.zeros_like(skeleton)
    if skeleton.any():
        distance, indices = ndi.distance_transform_edt(~skeleton, return_indices=True)
        attached = ((initial_a >= 0.5) | (initial_v >= 0.5)) & ~vessel & ~protected & (distance <= 2)
        ids = ids.copy()
        ids[attached] = ids[tuple(indices[:, attached])]

    valid = skeleton & (ids >= 0)
    count = np.maximum(1, np.bincount(ids[valid], minlength=n))
    means = np.zeros((n, 32), np.float32)
    for channel in range(32):
        total = np.bincount(ids[valid], weights=decoder[channel][valid], minlength=n)
        means[:, channel] = total / count
    desc = learned_probe.features(a, v, prior, crossing, od, ids, skeleton)
    data = dict(prior=prior, crossing=crossing, od=od, ids=ids, skeleton=skeleton, attached=attached)
    return data, desc, decoder.astype(np.float16), means


def fit_pixel_probe(model, rows, out, steps):
    """Sample pixels once per training image, then draw one image per update."""
    rng = np.random.default_rng(PIXEL_SEED)
    xs, ys = [], []
    for i, row in enumerate(rows, 1):
        raw, prior, label = load_case(row)
        data, desc, decoder, means = context_features(model, raw, prior)
        indices = rng.choice(label.size, size=PIXELS, replace=label.size < PIXELS)
        xs.append(pixel.assembled(desc.reshape(-1, 12)[indices], decoder.reshape(32, -1)[:, indices].T,
                                  means, data["ids"].ravel()[indices]))
        ys.append(learned_probe.targets(label).ravel()[indices])
        del data, desc, decoder, means
        print(f"Pixel features {i}/{len(rows)}", flush=True)

    xs = torch.from_numpy(np.stack(xs)).to(model.device)
    ys = torch.from_numpy(np.stack(ys)).to(model.device)
    torch.manual_seed(PIXEL_SEED + 2)
    probe = pixel.FeatureProbe().to(model.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    for index in np.random.default_rng(PIXEL_SEED + 1).integers(0, len(rows), size=steps):
        loss = pixel.loss_function(pixel.logits_to_joint(xs[int(index)], probe), ys[int(index)])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.save(probe.state_dict(), out / "post_context.pt")
    model.probe.load_state_dict(torch.load(out / "post_context.pt", map_location="cpu", weights_only=True))
    model.probe.eval().requires_grad_(False)


def fit_classifiers(model, rows, out, train_sha):
    """Both classifiers use the pixel probe outputs before bridging."""
    detector_x, detector_y, segment_x, segment_y, patient_ids = [], [], [], [], []
    for i, row in enumerate(rows, 1):
        raw, prior, label = load_case(row)
        data, desc, decoder, means = context_features(model, raw, prior)
        data["a"], data["v"] = pixel.predict(model.probe, desc, decoder, means,
                                              data["ids"], True, model.device)
        del desc, decoder
        proposals, table, _ = detector_rescore.extract_candidates(
            data["a"], data["v"], prior, data["crossing"], data["od"], PROPOSAL_THRESHOLD
        )
        _, _, components, match = instance_stats(label == 3, proposals > 0)
        if not np.array_equal(proposals, components):
            raise ValueError("Crossing component order differs from the instance matcher")
        positive = np.zeros(len(table))
        positive[match[match >= 0]] = 1
        detector_x.append(table)
        detector_y.append(positive)

        # The target is the fraction of annotated arterial nodes on each segment.
        features = identity.extract_features(data, means)
        ids = data["ids"]
        nodes = data["skeleton"] & (ids >= 0) & ~data["attached"]
        ga = np.bincount(ids[nodes & (label == 1)], minlength=len(means))
        gv = np.bincount(ids[nodes & (label == 2)], minlength=len(means))
        count = ga + gv
        valid = count > 0
        segment_x.append(features["decoder"][valid])
        segment_y.append(ga[valid] / count[valid])
        patient_ids.append(np.full(int(valid.sum()), row["patient_id"]))
        del data, features, means, ids
        print(f"Crossing and identity features {i}/{len(rows)}", flush=True)

    x, y = np.concatenate(detector_x), np.concatenate(detector_y)
    if not len(y):
        raise ValueError("No training proposals exceeded the crossing threshold")
    detector = detector_rescore.fit_logistic(x, y, ridge=RIDGE)
    detector.update(proposal_threshold=PROPOSAL_THRESHOLD, decision_threshold=DECISION_THRESHOLD,
                    features=detector_rescore.FEATURES)
    write_json(out / "crossing_model.json", detector)
    model.crossing_model = inference_crossing_adaptive.load_model(out / "crossing_model.json")
    counts = {"crossing_proposals": len(y), "crossing_positives": int(y.sum())}

    x, y, patients = np.concatenate(segment_x), np.concatenate(segment_y), np.concatenate(patient_ids)
    if not len(y):
        raise ValueError("No predicted segment contains labeled artery or vein nodes")
    families = {"segment_stats": x[:, :len(identity.STAT_NAMES)], "segment_decoder": x}
    models = {name: identity.fit_logistic(values, y, patients, ridge=RIDGE)
              for name, values in families.items()}
    write_json(out / "identity_models.json", {
        "stat_features": identity.STAT_NAMES,
        "decoder_features": identity.STAT_NAMES + [f"decoder_mean_{i}" for i in range(32)],
        "models": models,
        "fold_models": {name: {} for name in families},
    })
    choices = []
    for family in families:
        config = dict(id=f"{family}_c0.99_r0.0", family=family, goal="jump", confidence=0.99,
                      radius=0.0, min_class_nodes=2, min_minority_fraction=0.02, min_exclusive_nodes=10)
        choices.append({"config": config, "passed_train_gate": None})
    write_json(out / "identity_train_lock.json", {
        "models_sha256": sha256(out / "identity_models.json"),
        "selected": choices,
        "selection": "Fixed segment identity thresholds",
        "train_csv_sha256": train_sha,
        "supervised_segments": len(y),
    })
    model.identity = inference_identity.load_models(
        out / "identity_models.json", out / "identity_train_lock.json"
    )["models"]["segment_decoder"]
    return {**counts, "supervised_segments": len(y)}
