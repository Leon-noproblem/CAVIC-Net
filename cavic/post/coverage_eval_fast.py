import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, skeletonize

EIGHT = np.ones((3, 3), np.uint8)


def predicted_geometry(prior, artery, vein, crossing, optic_disc):
    # Identical rule to confidence_segment.py build_prediction_segments; geometry
    # depends on predictions and prior alone, never on GT.
    vessel = (prior >= 0.5) | (artery >= 0.5) | (vein >= 0.5)
    skeleton = skeletonize(vessel)
    degree = ndi.convolve(skeleton.astype(np.uint8), EIGHT, mode="constant") - skeleton
    protected = (
        ndi.binary_dilation(skeleton & (degree >= 3), structure=disk(1))
        | ndi.binary_dilation(crossing >= 0.5, structure=disk(2))
        | (optic_disc >= 0.5)
    )
    cut = skeleton & ~protected
    branch, number = ndi.label(cut, structure=EIGHT)
    components, _ = ndi.label(vessel, structure=EIGHT)
    assignment = np.full(vessel.shape, -1, np.int32)
    for index, region in enumerate(ndi.find_objects(components), 1):
        if region is None:
            continue
        component = components[region] == index
        support = cut[region] & component
        if not support.any():
            continue
        nearest = ndi.distance_transform_edt(~support, return_distances=False, return_indices=True)
        local_ids = branch[region][tuple(nearest)] - 1
        editable = component & ~protected[region]
        assignment[region][editable] = local_ids[editable]
    return vessel, cut, assignment, int(number), protected
