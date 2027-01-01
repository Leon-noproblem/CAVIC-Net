"""Continuous vessel probability maps for CAVIC-Net, computed on the native grid."""

from functools import cached_property
from hashlib import sha256
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image


ASSETS = Path(__file__).resolve().parents[1] / "assets"
DEFAULT_PRIOR = {"internal": "sloctolyzer", "ravir": "sloctolyzer", "iostar": "skelcon"}
PRIOR_CHOICES = ("auto", "sloctolyzer", "skelcon")
SLO_SHA256 = "f3b43ba5c17f1253c7970efff843ab0dc6c9ad2e30aacc55e0009b41ce8e4610"
DRIVE_SHA256 = "093bb2cd975b26309f2d755ac5ad0fad42ac5a14fcd3f5568cb20557dbc61f50"


class VesselPrior:
    """Choose a vessel prior without changing the artery/vein model.

    Both backends use local files. The model is loaded on the first prediction
    and reused for subsequent images.
    """

    def __init__(self, dataset, prior="auto", *, device="cpu", slo_root=None, skelcon_weights=None):
        self.dataset = dataset.lower()
        prior = prior.lower()
        if self.dataset not in DEFAULT_PRIOR or prior not in PRIOR_CHOICES:
            raise ValueError(f"Unknown dataset or prior: {dataset!r}, {prior!r}")
        self.name = DEFAULT_PRIOR[self.dataset] if prior == "auto" else prior
        self.device = "cpu" if self.dataset == "ravir" or self.name == "skelcon" else device
        self.slo_root = Path(slo_root or ASSETS / "SLOctolyzer").expanduser().resolve()
        self.skelcon_weights = Path(skelcon_weights or ASSETS / "SkelCon-main/onnx/drive.onnx").expanduser()

    @cached_property
    def _slo(self):
        import torch

        checkpoint = self.slo_root / "weights/slosegmenter_weights.pth"
        if not (self.slo_root / "sloctolyzer/segment/slo_inference.py").is_file():
            raise FileNotFoundError(f"Expected the SLOctolyzer SDK in {self.slo_root}. Set --slo-root.")
        if sha256(checkpoint.read_bytes()).hexdigest() != SLO_SHA256:
            raise ValueError(f"SLOctolyzer v1.0 weight checksum mismatch: {checkpoint}")
        sys.path.insert(0, str(self.slo_root))
        from sloctolyzer.segment import slo_inference as sdk

        # The verified v1.0 file contains a complete module. Load it explicitly
        # for PyTorch 2.6, retaining the SDK's transforms and predict_img method.
        class LocalSegmenter(sdk.SLOSegmenter):
            def __init__(self, device):
                self.device = device
                self.threshold = 0.5
                self.transform = sdk.get_default_img_transforms()
                self.model = torch.load(checkpoint, map_location=device, weights_only=False)
                self.model.eval().requires_grad_(False)

        return LocalSegmenter(self.device)

    @cached_property
    def _skelcon(self):
        import albumentations as aug
        import onnxruntime as ort

        if aug.__version__ != "1.3.1" or ort.__version__ != "1.22.1":
            raise RuntimeError("SkelCon requires albumentations 1.3.1 and onnxruntime 1.22.1.")
        if sha256(self.skelcon_weights.read_bytes()).hexdigest() != DRIVE_SHA256:
            raise ValueError(f"SkelCon DRIVE weight checksum mismatch: {self.skelcon_weights}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(self.skelcon_weights), sess_options=options,
                                    providers=["CPUExecutionProvider"])

    def predict(self, image: Image.Image) -> np.ndarray:
        """Return an H x W float32 map. Keep the input color mode until enhancement."""
        if self.name == "skelcon":
            import albumentations as aug
            import cv2

            session = self._skelcon
            rgb = image.convert("RGB")
            seed = int(sha256(rgb.tobytes()).hexdigest()[:8], 16)
            raw = np.asarray(image if image.mode == "L" else rgb)
            # Reproduce the image-specific augmentation without reseeding training.
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                random.seed(seed)
                np.random.seed(seed)
                enhance = aug.Compose([aug.CLAHE(p=1), aug.RandomGamma(p=1)])
                enhanced = enhance(image=raw)["image"]
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
            if enhanced.ndim == 3:
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
            tensor = enhanced.astype(np.float32)[None, None] / 255.0
            result, = session.run(None, {session.get_inputs()[0].name: tensor})
            prior = result.squeeze()
        else:
            import torch

            raw = np.asarray(image.convert("L"))
            if self.dataset == "internal":
                with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=True):
                    prior = self._slo.predict_img(raw, soft_pred=True)
            else:
                prior = self._slo.predict_img(raw, soft_pred=True)

        prior = np.asarray(prior, dtype=np.float32)
        if prior.shape != (image.height, image.width) or not (0 <= prior.min() <= prior.max() <= 1):
            raise ValueError(f"{self.name} returned an invalid probability map for {image.size}.")
        return prior
