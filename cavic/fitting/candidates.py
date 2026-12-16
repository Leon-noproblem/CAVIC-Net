"""Training-only locations for the independent crossing head."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


EIGHT = np.ones((3, 3), np.uint8)
JITTERS = ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8))


def _centers(mask, scores=None):
    labels, _ = ndi.label(mask, EIGHT)
    for component, box in enumerate(ndi.find_objects(labels), 1):
        support = labels[box] == component
        if scores is None:
            pixels = np.argwhere(support)
            distances = np.sum((pixels - pixels.mean(axis=0)) ** 2, axis=1)
            # Select a real component pixel, resolving ties in raster order.
            y, x = pixels[np.flatnonzero(np.isclose(distances, distances.min()))[0]]
        else:
            local = scores[box]
            y, x = np.argwhere(support & (local == local[support].max()))[0]
        yield int(y + box[0].start), int(x + box[1].start)


def training_centers(label, probability, seed):
    """One center and four offsets per crossing, plus up to 16 negatives per pool."""
    h, w = label.shape
    centers = []
    for y, x in _centers(label == 3):
        seen = set()
        for dy, dx in JITTERS:
            point = (min(h - 1, max(0, y + dy)), min(w - 1, max(0, x + dx)))
            if point not in seen:
                centers.append(point)
                seen.add(point)

    # A negative 96 x 96 crop must fit inside the image and contain no crossing.
    integral = np.pad(label == 3, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    half = 48

    def negative(point):
        y, x = point
        y0, y1, x0, x1 = y - half, y + half, x - half, x + half
        if not (0 <= y0 and y1 <= h and 0 <= x0 and x1 <= w):
            return False
        return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0] == 0

    artery, vein = skeletonize(label == 1), skeletonize(label == 2)
    bifurcation = np.zeros(label.shape, bool)
    for skeleton in (artery, vein):
        degree = ndi.convolve(skeleton.astype(np.uint8), EIGHT, mode="constant") - skeleton
        bifurcation |= skeleton & (degree >= 3)
    near = artery & (ndi.distance_transform_edt(label != 2) <= 8)
    near |= vein & (ndi.distance_transform_edt(label != 1) <= 8)
    pools = (
        _centers((probability >= 0.5) & np.isin(label, (1, 2)), probability),
        _centers(bifurcation),
        _centers(near),
        ((y, x) for y in range(half, h - half + 1, 32)
         for x in range(half, w - half + 1, 32) if label[y, x] == 0),
    )
    rng = np.random.default_rng(seed)
    used = set()
    for points in pools:
        pool = sorted({p for p in points if negative(p)})
        selected = 0
        for index in rng.permutation(len(pool)):
            point = pool[index]
            if point in used:
                continue
            used.add(point)
            centers.append(point)
            selected += 1
            if selected == 16:
                break
    return centers
