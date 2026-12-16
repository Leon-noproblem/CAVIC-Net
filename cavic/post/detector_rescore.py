import itertools

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import expit
from skimage.morphology import disk, skeletonize

from .crossing_methods import angle, branches

EIGHT = np.ones((3, 3), bool)
FEATURES = [
    "log_area",
    "max_head",
    "mean_head",
    "std_head",
    "q25_head",
    "q75_head",
    "extent",
    "elongation",
    "mean_prior",
    "mean_max_av",
    "dual_fraction",
    "od_fraction",
    "core_skeleton_length",
    "junction_pixels",
    "max_degree",
    "branches",
    "arterial_branches",
    "venous_branches",
    "mean_identity_abs",
    "max_pair_angle",
    "best_a_angle",
    "best_v_angle",
    "joint_av_pair_score",
    "min_joint_angle",
    "four_arm_pairing_margin",
]


def extract_candidates(a, v, prior, pc, od, proposal_threshold):
    arrays = tuple(map(np.asarray, (a, v, prior, pc, od)))
    if arrays[0].ndim != 2 or any(x.shape != arrays[0].shape for x in arrays[1:]):
        raise ValueError("Expected five matching 2D prediction arrays")
    a, v, prior, pc, od = arrays
    labels, n = ndi.label(pc >= proposal_threshold, EIGHT)
    sk = skeletonize((prior >= 0.5) & (od < 0.5))
    degree = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8)) - sk
    features = []
    metadata = []
    for cid, sl in enumerate(ndi.find_objects(labels), 1):
        yy, xx = np.nonzero(labels[sl] == cid)
        yy += sl[0].start
        xx += sl[1].start
        d = (yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2
        j = np.lexsort((xx, yy, d))[0]
        cy, cx = int(yy[j]), int(xx[j])
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        y0, y1 = max(0, cy - 32), min(a.shape[0], cy + 33)
        x0, x1 = max(0, cx - 32), min(a.shape[1], cx + 33)
        core = ndi.binary_dilation(labels[y0:y1, x0:x1] == cid, structure=disk(2))
        bs = branches(sk[y0:y1, x0:x1], core, (cy - y0, cx - x0), a[y0:y1, x0:x1], v[y0:y1, x0:x1])
        identity = np.array([b["identity"] for b in bs])
        pairs = list(itertools.combinations(range(len(bs)), 2))
        angles = {p: angle(bs[p[0]], bs[p[1]]) for p in pairs}
        ap = [p for p in pairs if min(identity[list(p)]) >= 0.05]
        vp = [p for p in pairs if max(identity[list(p)]) <= -0.05]
        joints = [
            (
                angles[pa] / 180
                + angles[pv] / 180
                + float(identity[list(pa)].sum() - identity[list(pv)].sum()),
                min(angles[pa], angles[pv]),
            )
            for pa in ap
            for pv in vp
            if not set(pa) & set(pv)
        ]
        joint = max(joints, default=(0.0, 0.0))
        margin = 0.0
        if len(bs) == 4:
            scores = sorted(
                [
                    angles[p1] + angles[p2]
                    for p1, p2 in [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
                ],
                reverse=True,
            )
            margin = scores[0] - scores[1]
        p = pc[yy, xx]
        local_sk = sk[y0:y1, x0:x1] & core
        ds = degree[y0:y1, x0:x1][local_sk]
        features.append(
            [
                np.log1p(len(yy)),
                p.max(),
                p.mean(),
                p.std(),
                np.quantile(p, 0.25),
                np.quantile(p, 0.75),
                len(yy) / (h * w),
                max(h, w) / max(1, min(h, w)),
                prior[yy, xx].mean(),
                np.maximum(a[yy, xx], v[yy, xx]).mean(),
                ((a[yy, xx] >= 0.5) & (v[yy, xx] >= 0.5)).mean(),
                (od[yy, xx] >= 0.5).mean(),
                local_sk.sum(),
                (ds >= 3).sum(),
                ds.max() if len(ds) else 0,
                len(bs),
                (identity >= 0.05).sum(),
                (identity <= -0.05).sum(),
                np.abs(identity).mean() if len(identity) else 0,
                max(angles.values(), default=0) / 180,
                max((angles[p] for p in ap), default=0) / 180,
                max((angles[p] for p in vp), default=0) / 180,
                joint[0],
                joint[1] / 180,
                margin / 180,
            ]
        )
        metadata.append(dict(candidate_id=cid, y=cy, x=cx, area=len(yy)))
    return labels, np.asarray(features, dtype=float).reshape(n, len(FEATURES)), metadata


def fit_logistic(x, y, ridge):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    n = len(y)

    def objective(w):
        logits = z @ w[:-1] + w[-1]
        loss = np.logaddexp(0, logits).sum() - y @ logits + 0.5 * ridge * (w[:-1] @ w[:-1])
        residual = expit(logits) - y
        grad = np.r_[z.T @ residual + ridge * w[:-1], residual.sum()]
        return float(loss / n), grad / n

    fit = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-10},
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


def score_features(x, model):
    return expit(((x - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"])


def apply_model(a, v, prior, pc, od, model):
    labels, x, rows = extract_candidates(a, v, prior, pc, od, model["proposal_threshold"])
    scores = score_features(x, model)
    decision = np.r_[False, scores >= model["decision_threshold"]][labels]
    scoremap = np.r_[0.0, scores][labels].astype(np.float32)
    return (
        decision,
        scoremap,
        [
            dict(row, score=float(score), accepted=bool(score >= model["decision_threshold"]))
            for row, score in zip(rows, scores)
        ],
    )
