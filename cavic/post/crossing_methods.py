import heapq
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk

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
            dict(entry=entry, q=q, direction=direction, identity=identity, length=max(dist.values()))
        )
    return sorted(found, key=lambda b: (-b["length"], b["entry"]))[:8]


def angle(a, b):
    x, y = a["direction"], b["direction"]
    return float(
        np.degrees(np.arccos(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)))
    )
