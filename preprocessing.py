"""Preprocessing from the paper: bad-channel repair, pixel normalisation, sliding-window binning."""
import numpy as np


def fix_bad_channels(cube, z=6.0):
    """Eq.(1): replace defective channels by the mean of their two neighbours.
    A channel is 'defective' if its image-mean deviates from its neighbours' mean robustly."""
    m = cube.reshape(-1, cube.shape[-1]).mean(0)
    resid = m[1:-1] - 0.5 * (m[:-2] + m[2:])
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
    bad = np.where(np.abs(resid - np.median(resid)) > z * 1.4826 * mad)[0] + 1
    out = cube.copy()
    for i in bad:
        out[..., i] = 0.5 * (out[..., i - 1] + out[..., i + 1])
    return out


def image_norm(cube):                              # Eq.(8) IN
    return cube / cube.max()


def pixel_norm(cube):                              # Eq.(9)-(10) PN: divide each channel by its spatial mean
    return cube / (cube.reshape(-1, cube.shape[-1]).mean(0) + 1e-9)


def mean_std_norm(cube):                           # Eq.(11)-(12) MSN
    f = cube.reshape(-1, cube.shape[-1])
    return (cube - f.mean(0)) / (f.std(0) + 1e-9)


NORMS = {"none": lambda c: c, "IN": image_norm, "PN": pixel_norm, "MSN": mean_std_norm}


def bin_features(x, window=5, trim=10):
    """Sliding-window averaging (Eq.14-15): trim noisy edge bands, average windows of
    `window` bands, append the overall mean as an extra feature. x: (..., C)."""
    x = x[..., trim:x.shape[-1] - trim]
    n = (x.shape[-1] // window) * window
    b = x[..., :n].reshape(*x.shape[:-1], n // window, window).mean(-1)
    return np.concatenate([b, x.mean(-1, keepdims=True)], -1)


def build_features(cube, norm="PN", binning=True, window=5):
    c = NORMS[norm](fix_bad_channels(cube))
    return bin_features(c, window) if binning else c
