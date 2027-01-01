import numpy as np
from scipy import ndimage as ndi

from .adaptive_bridge import repair as adaptive_bridge
from .detector_rescore import apply_model
from .inference_crossing import BRIDGE_CONFIG, load_model


def infer_crossing(a, v, prior, original_crossing, od, model=None):
    """Return ((A,V), full_detection, metadata); does not read GT."""
    if model is None:
        model = load_model()
    full, _, decisions = apply_model(a, v, prior, original_crossing, od, model)
    components, n = ndi.label(full, np.ones((3, 3), bool))
    original_core = full & (original_crossing >= 0.5)
    has_core = np.bincount(components[original_core], minlength=n + 1) > 0
    fallback = ~has_core
    fallback[0] = False
    bridge_core = original_core | fallback[components]
    _, core_count = ndi.label(bridge_core, np.ones((3, 3), bool))
    new_a, new_v, bridge_meta = adaptive_bridge(a, v, prior, bridge_core, od, BRIDGE_CONFIG)
    meta = dict(
        detector_model_sha256=model.get("_model_file_sha256"),
        proposal_threshold=model["proposal_threshold"],
        decision_threshold=model["decision_threshold"],
        detector_representation="full_accepted_components",
        bridge_representation="original_core_with_full_fallback",
        proposal_components=len(decisions),
        accepted_components=n,
        bridge_core_components=core_count,
        fallback_components=int(fallback.sum()),
        candidate_decisions=decisions,
        bridge=bridge_meta,
        bridge_width="adaptive_predicted_arm_radius",
        gt_used=False,
        per_image_cache_used=False,
    )
    return (new_a, new_v), full, meta
