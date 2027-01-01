import hashlib
import json
from pathlib import Path

from .segment_identity_probe import (
    STAT_NAMES,
    apply_identity,
    extract_features,
    predict_identity,
)

FAMILIES = ("segment_stats", "segment_decoder")
INPUTS = ("a", "v", "prior", "crossing", "od", "ids", "skeleton", "attached")


def load_models(models_path=None, lock_path=None):
    root = Path(__file__).resolve().parent / "segment_probe_r1"
    models_path = Path(models_path) if models_path is not None else root / "models.json"
    lock_path = Path(lock_path) if lock_path is not None else root / "TRAIN_LOCK.json"
    raw = models_path.read_bytes()
    lock_raw = lock_path.read_bytes()
    trained = json.loads(raw)
    lock = json.loads(lock_raw)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != lock["models_sha256"]:
        raise ValueError("Identity model differs from TRAIN_LOCK")
    if trained["stat_features"] != STAT_NAMES or trained["decoder_features"] != STAT_NAMES + [
        f"decoder_mean_{i}" for i in range(32)
    ]:
        raise ValueError("Identity feature schema differs")
    choices = {r["config"]["family"]: r for r in lock["selected"]}
    bundle = dict(
        models={},
        fold_models={},
        models_sha256=digest,
        train_lock_sha256=hashlib.sha256(lock_raw).hexdigest(),
    )
    for family in FAMILIES:
        selected = choices[family]
        dimension = len(STAT_NAMES) + (32 if family == "segment_decoder" else 0)
        estimators = {"full": trained["models"][family], **trained["fold_models"][family]}
        for estimator in estimators.values():
            if any(len(estimator[k]) != dimension for k in ("mean", "scale", "coef")) or any(
                x <= 0 for x in estimator["scale"]
            ):
                raise ValueError("Identity model coefficient schema differs")
        metadata = dict(
            family=family,
            config=selected["config"],
            passed_train_gate=selected["passed_train_gate"],
            models_sha256=bundle["models_sha256"],
            train_lock_sha256=bundle["train_lock_sha256"],
        )
        bundle["models"][family] = dict(
            metadata, estimator=trained["models"][family], prediction_kind="full_train_fit"
        )
        bundle["fold_models"][family] = {
            pid: dict(
                metadata,
                estimator=estimator,
                prediction_kind="leave_one_patient_out",
                heldout_patient=pid,
            )
            for pid, estimator in trained["fold_models"][family].items()
        }
    return bundle


def infer_identity(data, decoder_means, *, model):
    """Return ((A,V), metadata); all decisions use prediction arrays only."""
    inputs = {name: data[name] for name in INPUTS}
    description = extract_features(inputs, decoder_means)
    field = "decoder" if model["family"] == "segment_decoder" else "stats"
    score = predict_identity(description[field], model["estimator"])
    a, v, meta = apply_identity(inputs, description, score, model["config"])
    meta.update(
        identity_models_sha256=model["models_sha256"],
        identity_train_lock_sha256=model["train_lock_sha256"],
        identity_prediction_kind=model["prediction_kind"],
        identity_passed_train_gate=model["passed_train_gate"],
        gt_used=False,
        per_image_prediction_cache_used=False,
    )
    return (a, v), meta
