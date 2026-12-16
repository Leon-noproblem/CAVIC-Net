"""Build the four-scale network or restore a fitted CAVIC-Net pipeline."""

from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from .models.crossing_branch import OldHeadBranch
from .models.network import CrossTopoAVOD
from .post import coverage_eval_fast as geometry
from .post import inference_crossing_adaptive, inference_identity
from .post.learned_feature_probe import FeatureProbe, predict
from .post.learned_probe import features

MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]


def build_network(rlad_weights=None):
    """No downloads. Supply the original RLAD model.safetensors for encoder initialization."""
    return CrossTopoAVOD(rlad_weights=rlad_weights)


class CAVICNet:
    """Restore the main checkpoint, then optionally restore its fold-specific fitted modules."""

    def __init__(self, checkpoint, fit_dir=None, device="cpu"):
        self.device = torch.device(device)
        self.net = build_network()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.net.load_state_dict(weights["model_state"], strict=True)
        del weights
        self.net.to(self.device).eval().requires_grad_(False)
        self.head = OldHeadBranch(self.net.crossing_head).to(self.device)
        self.probe = FeatureProbe().to(self.device)
        self.captures, self.a0l, self.v0l = [], [], []
        self.net.crossing_head.register_forward_pre_hook(
            lambda m, x: self.captures.append(x[0].detach())
        )
        self.net.artery_head.register_forward_hook(lambda m, x, y: self.a0l.append(y.detach()))
        self.net.vein_head.register_forward_hook(lambda m, x, y: self.v0l.append(y.detach()))
        self.crossing_model = None
        if fit_dir is not None:
            fit = Path(fit_dir)
            cross = torch.load(fit / "cross_head.pth", map_location="cpu", weights_only=True)
            self.head.load_state_dict(cross.get("model_state", cross))
            self.probe.load_state_dict(
                torch.load(fit / "post_context.pt", map_location="cpu", weights_only=True)
            )
            self.head.eval().requires_grad_(False)
            self.probe.eval().requires_grad_(False)
            self.crossing_model = inference_crossing_adaptive.load_model(fit / "crossing_model.json")
            self.identity = inference_identity.load_models(
                fit / "identity_models.json", fit / "identity_train_lock.json"
            )["models"]["segment_decoder"]

    def predict(self, raw, prior):
        """Predict on the native grid using a continuous vessel prior."""
        if self.crossing_model is None:
            raise RuntimeError("Full prediction requires the fitted modules. Run fit.py first.")

        raw, prior = np.asarray(raw), np.asarray(prior, dtype=np.float32)
        if (
            raw.ndim != 2
            or prior.shape != raw.shape
            or any(n < 1 or n > 1024 or n % 2 for n in raw.shape)
            or not np.isfinite(raw).all()
            or not np.isfinite(prior).all()
            or raw.min() < 0
            or raw.max() > 255
            or prior.min() < 0
            or prior.max() > 1
        ):
            raise ValueError("Expected even native grayscale dimensions <=1024 and matching prior")
        h, w = raw.shape
        sy, sx = (1024 - h) // 2, (1024 - w) // 2
        padding = ((sy, sy), (sx, sx))
        im = torch.from_numpy(np.pad(raw.astype(np.float32), padding, mode="edge").copy())[None]
        image = ((im.expand(3, -1, -1) / 255 - MEAN) / STD).contiguous()[None].to(self.device)
        vp = torch.from_numpy(np.pad(prior, padding, mode="edge").copy())[None, None].to(self.device)
        self.captures.clear()
        self.a0l.clear()
        self.v0l.clear()
        with torch.inference_mode():
            out = self.net(image, vp)
            z = self.captures[0]
            pc = self.head(z).sigmoid()[0, 0, sy : sy + h, sx : sx + w].cpu().numpy()
            a0 = self.a0l[0].sigmoid()[0, 0, sy : sy + h, sx : sx + w].cpu().numpy()
            v0 = self.v0l[0].sigmoid()[0, 0, sy : sy + h, sx : sx + w].cpu().numpy()
            a, v, od = [
                out[k].sigmoid()[0, 0, sy : sy + h, sx : sx + w].cpu().numpy()
                for k in ("artery", "vein", "optic_disc")
            ]
            f = z[0, :32, sy : sy + h, sx : sx + w].float().cpu().numpy()
        zeros = np.zeros_like(prior)
        vessel, skel, ids, n, protected = geometry.predicted_geometry(prior, zeros, zeros, pc, od)
        if skel.any():
            distance, indices = ndi.distance_transform_edt(~skel, return_indices=True)
            attached = ((a0 >= 0.5) | (v0 >= 0.5)) & ~vessel & ~protected & (distance <= 2)
            ids = ids.copy()
            ids[attached] = ids[tuple(indices[:, attached])]
        else:
            attached = np.zeros_like(skel)
        good = skel & (ids >= 0)
        den = np.bincount(ids[good], minlength=n)
        means = np.zeros((n, 32), np.float32)
        for i in range(32):
            means[:, i] = np.bincount(ids[good], weights=f[i][good], minlength=n) / np.maximum(den, 1)
        desc = features(a, v, prior, pc, od, ids, skel)
        pa, pv = predict(self.probe, desc, f.astype(np.float16), means, ids, True, self.device)
        (ba, bv), det, bridge_meta = inference_crossing_adaptive.infer_crossing(
            pa, pv, prior, pc, od, model=self.crossing_model
        )
        base = dict(
            a=ba, v=bv, prior=prior, crossing=pc, od=od, ids=ids, skeleton=skel, attached=attached
        )
        (ca, cv), identity_meta = inference_identity.infer_identity(base, means, model=self.identity)
        return dict(
            artery=ca,
            vein=cv,
            crossing=det,
            optic_disc=od,
            original_crossing=pc,
            bridge_metadata=bridge_meta,
            identity_metadata=identity_meta,
            baseline_artery=a,
            baseline_vein=v,
            baseline_optic_disc=od,
            initial_artery=a0,
            initial_vein=v0,
        )
