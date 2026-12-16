import heapq
import itertools
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array
from skimage.morphology import disk, skeletonize

EIGHT = np.ones((3, 3), bool)
STEPS = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def branches(sk, core, center, a, v):
    """Local skeleton arms with 10-pixel tangents and distal identity evidence."""
    cc, n = ndi.label(sk & ~core, EIGHT)
    adjacent = ndi.binary_dilation(core, structure=disk(1))
    found = []
    for k in range(1, n + 1):
        mask = cc == k
        pts = np.argwhere(mask & adjacent)
        if not len(pts):
            continue
        entry = tuple(
            min(map(tuple, pts), key=lambda p: ((p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2, p))
        )
        dist = {entry: 0.0}
        queue = [(0.0, *entry)]
        while queue:
            d, y, x = heapq.heappop(queue)
            if d != dist[(y, x)]:
                continue
            for dy, dx, w in STEPS:
                yy, xx = y + dy, x + dx
                if 0 <= yy < sk.shape[0] and 0 <= xx < sk.shape[1] and mask[yy, xx]:
                    nd = d + w
                    if nd < dist.get((yy, xx), np.inf):
                        dist[(yy, xx)] = nd
                        heapq.heappush(queue, (nd, yy, xx))
        eligible = [p for p, d in dist.items() if d >= 10.0]
        if not eligible:
            continue
        q = min(eligible, key=lambda p: (dist[p], p))
        sample = [p for p, d in dist.items() if 5.0 <= d <= 15.0]
        yy, xx = np.array(sample).T
        identity = float(np.mean(a[yy, xx] - v[yy, xx]))
        direction = np.array(q, dtype=float) - entry
        found.append(
            dict(
                entry=entry,
                q=q,
                direction=direction,
                identity=identity,
                length=max(dist.values()),
                samples=sample,
            )
        )
    return sorted(found, key=lambda b: (-b["length"], b["entry"]))[:8]


def angle(a, b):
    x, y = a["direction"], b["direction"]
    return float(
        np.degrees(np.arccos(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)))
    )


def repair(a, v, prior, crossing, od, config):
    a, v, prior, crossing, od = map(np.asarray, (a, v, prior, crossing, od))
    if a.ndim != 2 or any(x.shape != a.shape for x in (v, prior, crossing, od)):
        raise ValueError("expected matching 2D probability maps")
    oa, ov = a.copy(), v.copy()
    sk = skeletonize((prior >= 0.5) & (od < 0.5))
    labels, n = ndi.label(crossing >= 0.5, EIGHT)
    meta = dict(
        centers=n,
        with_four_arms=0,
        paired=0,
        bridged=0,
        centers_with_added_positives=0,
        added_a_pixels=0,
        added_v_pixels=0,
        details=[],
    )
    for cid, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        yy, xx = np.nonzero(labels[sl] == cid)
        yy += sl[0].start
        xx += sl[1].start
        d = (yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2
        j = np.lexsort((xx, yy, d))[0]
        cy, cx = int(yy[j]), int(xx[j])
        y0, y1 = max(0, cy - 32), min(a.shape[0], cy + 33)
        x0, x1 = max(0, cx - 32), min(a.shape[1], cx + 33)
        sa, sv, sp, so = [x[y0:y1, x0:x1] for x in (a, v, prior, od)]
        component = labels[y0:y1, x0:x1] == cid
        core = ndi.binary_dilation(component, structure=disk(2))
        center = (cy - y0, cx - x0)
        if so[center] >= 0.5:
            continue
        bs = branches(sk[y0:y1, x0:x1], core, center, sa, sv)
        row = dict(
            center_id=cid,
            y=cy,
            x=cx,
            branches=len(bs),
            branch_identity=[b["identity"] for b in bs],
            status="insufficient_arms",
        )
        if len(bs) < 4:
            meta["details"].append(row)
            continue
        meta["with_four_arms"] += 1
        pairs = list(itertools.combinations(range(len(bs)), 2))
        ap = [
            p
            for p in pairs
            if min(bs[i]["identity"] for i in p) >= config["margin"] and angle(bs[p[0]], bs[p[1]]) >= 120
        ]
        vp = [
            p
            for p in pairs
            if max(bs[i]["identity"] for i in p) <= -config["margin"]
            and angle(bs[p[0]], bs[p[1]]) >= 120
        ]
        options = []
        for pa in ap:
            for pv in vp:
                if set(pa) & set(pv):
                    continue
                score = angle(bs[pa[0]], bs[pa[1]]) / 180 + angle(bs[pv[0]], bs[pv[1]]) / 180
                score += sum(bs[i]["identity"] for i in pa) - sum(bs[i]["identity"] for i in pv)
                options.append((score, pa, pv))
        if not options:
            row["status"] = "no_identity_consistent_disjoint_pair"
            meta["details"].append(row)
            continue
        pair_score, pa, pv = max(options, key=lambda r: (r[0], r[1], r[2]))
        meta["paired"] += 1
        support = np.maximum(sp, np.maximum(sa, sv))
        # A central anchor comes from the predicted crossing component, never GT.
        central = np.argwhere(core & (so < 0.5))
        anchor = tuple(
            min(
                map(tuple, central),
                key=lambda p: ((p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2 - 0.5 * support[p], p),
            )
        )
        paths = []
        width_details = []
        for pair, prob in ((pa, sa), (pv, sv)):
            q1, q2 = [bs[i]["q"] for i in pair]
            yygrid, xxgrid = np.indices(sp.shape)
            p1, p2 = np.array(q1), np.array(q2)
            vec = p2 - p1
            t = np.clip(((yygrid - p1[0]) * vec[0] + (xxgrid - p1[1]) * vec[1]) / float(vec @ vec), 0, 1)
            line_dist = np.hypot(yygrid - (p1[0] + t * vec[0]), xxgrid - (p1[1] + t * vec[1]))
            cost = 1 + 3 * (1 - support) + 2 * (1 - prob) + 0.3 * line_dist
            cost[so >= 0.5] = 1e6
            one, _ = route_through_array(cost, q1, anchor, fully_connected=True, geometric=True)
            two, _ = route_through_array(cost, anchor, q2, fully_connected=True, geometric=True)
            path = np.asarray(one + two[1:], dtype=int)
            direct = np.linalg.norm(p1 - anchor) + np.linalg.norm(p2 - anchor)
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if (
                length > 1.5 * direct + 3
                or np.any(so[tuple(path.T)] >= 0.5)
                or np.mean(support[tuple(path.T)] < config["min_support"]) > 0.15
            ):
                paths = []
                break
            # Estimate radius away from the core using the predicted class mask.
            # Distance to the nearest background is measured at skeleton-arm
            # points 5 to 15 pixels along the arm. Subtract half a pixel to approximate
            # the distance from center to the outer boundary of foreground cells.
            distance_to_background = ndi.distance_transform_edt(prob >= 0.5)
            radii = []
            sample_counts = []
            for branch_id in pair:
                branch = bs[branch_id]
                samples = np.asarray(branch["samples"], dtype=int)
                yy, xx = samples.T
                valid = (~core[yy, xx]) & (so[yy, xx] < 0.5) & (prob[yy, xx] >= 0.5)
                values = distance_to_background[yy[valid], xx[valid]]
                radii.append(float(max(0.0, np.median(values) - 0.5)) if len(values) else 0.0)
                sample_counts.append(int(len(values)))
            # For each nearby pixel, use the radius of its nearest centerline
            # point; interpolate between the radii measured on the two arms.
            mask = np.zeros(sp.shape, bool)
            mask[tuple(path.T)] = True
            along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            fraction = along / along[-1] if along[-1] > 0 else np.zeros_like(along)
            radius_map = np.zeros(sp.shape, float)
            radius_map[tuple(path.T)] = radii[0] * (1 - fraction) + radii[1] * fraction
            dist, nearest = ndi.distance_transform_edt(~mask, return_indices=True)
            nearest_radius = radius_map[tuple(nearest)]
            mask |= (dist <= nearest_radius) & (support >= config["min_support"]) & (so < 0.5)
            width_details.append(
                dict(
                    arm_radii_px=radii,
                    arm_sample_counts=sample_counts,
                    centerline_pixels=int(len(path)),
                    expanded_pixels=int(mask.sum()),
                )
            )
            paths.append(mask)
        if len(paths) != 2:
            row["status"] = "path_support_rejected"
            meta["details"].append(row)
            continue
        ra, rv = oa[y0:y1, x0:x1], ov[y0:y1, x0:x1]
        added_a = int((paths[0] & (ra < 0.5)).sum())
        added_v = int((paths[1] & (rv < 0.5)).sum())
        ra[paths[0]] = np.maximum(ra[paths[0]], 0.55)
        rv[paths[1]] = np.maximum(rv[paths[1]], 0.55)
        meta["bridged"] += 1
        meta["centers_with_added_positives"] += int(added_a + added_v > 0)
        row.update(
            status="bridged",
            a_pair=list(pa),
            v_pair=list(pv),
            pair_score=pair_score,
            a_path_pixels=int(paths[0].sum()),
            v_path_pixels=int(paths[1].sum()),
            added_a_pixels=added_a,
            added_v_pixels=added_v,
            artery_width=width_details[0],
            vein_width=width_details[1],
        )
        meta["details"].append(row)
    meta["added_a_pixels"] = int(((oa >= 0.5) & (a < 0.5)).sum())
    meta["added_v_pixels"] = int(((ov >= 0.5) & (v < 0.5)).sum())
    meta["changed_pixels"] = int(((oa != a) | (ov != v)).sum())
    meta["crossing_head_unchanged"] = True
    return oa, ov, meta
