import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import expit

from . import run_optimization as common

STAT_NAMES = [
    "log_nodes",
    "mean_a",
    "mean_v",
    "mean_difference",
    "mean_abs_difference",
    "std_difference",
    "mean_max_av",
    "mean_prior",
    "exclusive_a_fraction",
    "exclusive_v_fraction",
    "dual_fraction",
    "missing_fraction",
    "weighted_a_vote",
    "exclusive_minority_fraction",
    "mean_crossing",
    "mean_optic_disc",
]


def extract_features(data, decoder_means):
    """Prediction-only candidate descriptors and propagation geometry."""
    a, v = data["a"], data["v"]
    ids = data["ids"]
    sk = np.asarray(data["skeleton"], bool)
    n = int(ids.max()) + 1
    if decoder_means.shape != (n, 32):
        raise ValueError("Decoder means do not align with candidate IDs")
    protected = ndi.binary_dilation(data["crossing"] >= 0.5, iterations=2) | (data["od"] >= 0.5)
    nodes = sk & (ids >= 0) & ~np.asarray(data["attached"], bool) & ~protected
    index = ids[nodes]
    count = np.bincount(index, minlength=n)
    den = np.maximum(count, 1)

    def mean(values):
        return np.bincount(index, weights=values[nodes], minlength=n) / den

    state = common.states(a, v)
    ca = np.bincount(index[state[nodes] == 1], minlength=n)
    cv = np.bincount(index[state[nodes] == 2], minlength=n)
    exclusive = ca + cv
    difference = a - v
    wa = np.bincount(
        index, weights=np.where(state[nodes] == 1, np.abs(difference[nodes]), 0.0), minlength=n
    )
    wv = np.bincount(
        index, weights=np.where(state[nodes] == 2, np.abs(difference[nodes]), 0.0), minlength=n
    )
    vote = np.divide(wa, wa + wv, out=np.full(n, 0.5), where=(wa + wv) > 0)
    minority = np.minimum(ca, cv) / np.maximum(exclusive, 1)
    md = mean(difference)
    stats = np.column_stack(
        (
            np.log1p(count),
            mean(a),
            mean(v),
            md,
            mean(np.abs(difference)),
            np.sqrt(np.maximum(0, mean(difference * difference) - md * md)),
            mean(np.maximum(a, v)),
            mean(data["prior"]),
            ca / den,
            cv / den,
            mean((state == 3).astype(float)),
            mean((state == 0).astype(float)),
            vote,
            minority,
            mean(data["crossing"]),
            mean(data["od"]),
        )
    )
    distance, nearest = ndi.distance_transform_edt(~sk, return_indices=True)
    ny, nx = nearest
    eligible = (
        (ids >= 0)
        & (ids == ids[ny, nx])
        & ~protected
        & ~np.asarray(data["attached"], bool)
        & (data["prior"] >= 0.5)
        & np.isin(state, (1, 2))
        & nodes[ny, nx]
    )
    return dict(
        stats=stats,
        decoder=np.column_stack((stats, np.asarray(decoder_means, float))),
        vote=vote,
        count=count,
        count_a=ca,
        count_v=cv,
        minority=minority,
        exclusive=exclusive,
        eligible=eligible,
        distance=distance,
        state=state,
    )


def fit_logistic(x, y, patients, ridge=10.0):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    _, inverse, count = np.unique(patients, return_inverse=True, return_counts=True)
    weight = 1 / count[inverse]
    weight *= len(weight) / weight.sum()

    def objective(w):
        logits = z @ w[:-1] + w[-1]
        residual = weight * (expit(logits) - y)
        loss = np.sum(weight * (np.logaddexp(0, logits) - y * logits)) + 0.5 * ridge * (w[:-1] @ w[:-1])
        grad = np.r_[z.T @ residual + ridge * w[:-1], residual.sum()]
        return float(loss / weight.sum()), grad / weight.sum()

    fit = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 600, "ftol": 1e-11},
    )
    if not fit.success:
        raise RuntimeError("Logistic fit failed: " + fit.message)
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=fit.x[:-1].tolist(),
        intercept=float(fit.x[-1]),
        ridge=ridge,
    )


def predict_identity(features, model):
    return expit(((features - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"])


def apply_identity(data, description, score, config):
    """Prediction-only identity swap; this function never accepts a GT label."""
    mixed = (
        (description["count_a"] >= config["min_class_nodes"])
        & (description["count_v"] >= config["min_class_nodes"])
        & (description["minority"] >= config["min_minority_fraction"])
        & (description["exclusive"] >= config["min_exclusive_nodes"])
    )
    confident = np.maximum(score, 1 - score) >= config["confidence"]
    active = mixed & confident
    target = np.where(score >= 0.5, 1, 2).astype(np.uint8)
    ids = data["ids"]
    valid = ids >= 0
    flip = np.zeros(ids.shape, bool)
    flip[valid] = active[ids[valid]] & (description["state"][valid] != target[ids[valid]])
    flip &= description["eligible"]
    if config["radius"] > 0:
        flip &= description["distance"] <= config["radius"]
    a, v = data["a"].copy(), data["v"].copy()
    a[flip], v[flip] = data["v"][flip], data["a"][flip]
    changed_ids = np.unique(ids[flip])
    return (
        a,
        v,
        dict(
            config=config["id"],
            family=config["family"],
            mixed_candidates=int(mixed.sum()),
            active_candidates=int(active.sum()),
            changed_candidates=len(changed_ids),
            changed_pixels=int(flip.sum()),
            changed_candidate_ids=changed_ids.tolist(),
            crossing_head_unchanged=True,
            exclusive_swap_only=True,
        ),
    )
