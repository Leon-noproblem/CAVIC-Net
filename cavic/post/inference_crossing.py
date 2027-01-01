import hashlib
import json
from pathlib import Path


from .detector_rescore import FEATURES

BRIDGE_CONFIG = dict(
    id="bridge_strict", family="cross_bridge", goal="ccr", margin=0.15, min_support=0.2, width=0
)


def load_model(path=None):
    path = Path(path) if path is not None else Path(__file__).with_name("candidate_model.json")
    raw = path.read_bytes()
    model = json.loads(raw)
    if model["features"] != FEATURES or any(
        len(model[key]) != len(FEATURES) for key in ("mean", "scale", "coef")
    ):
        raise ValueError("Detector model feature schema differs")
    model["_model_file_sha256"] = hashlib.sha256(raw).hexdigest()
    return model
