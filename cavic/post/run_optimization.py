import numpy as np


def states(a, v):
    return (a >= 0.5).astype(np.uint8) + 2 * (v >= 0.5).astype(np.uint8)
