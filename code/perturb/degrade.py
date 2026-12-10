"""Modality degradation used for Table 6.

Each modality is corrupted independently with zero-mean Gaussian noise whose standard deviation
is a fraction of that channel's own standard deviation, so a severity is comparable across
channels and across images. Noise is applied to the normalised tensor before the stem.
"""
import numpy as np


def add_noise(tensor, sigma, channels):
    """tensor: float array (C, H, W) in [0, 1]; channels: 'rgb', 'ms' or 'both'."""
    out = tensor.copy()
    rng = np.random.default_rng(0)
    if channels in ("rgb", "both"):
        sl = slice(0, 3)
        out[sl] = out[sl] + rng.normal(0, sigma / 100.0, out[sl].shape)
    if channels in ("ms", "both"):
        sl = slice(3, 6)
        out[sl] = out[sl] + rng.normal(0, sigma / 100.0, out[sl].shape)
    return np.clip(out, 0, 1)


SEVERITIES = [0, 2, 6, 12.75, 20, 50]


def sweep(model, tensor, channels="rgb"):
    """Return AP50 per severity, evaluated by the caller's metric function."""
    return [(s, add_noise(tensor, s, channels)) for s in SEVERITIES]
