"""Deterministic analysis functions from the pinned ``pyspeckle`` source."""

from __future__ import annotations

import numpy as np
import scipy.signal


def local_contrast(x, kernel):
    if np.ndim(x) != np.ndim(kernel):
        raise ValueError(
            "kernel must have the same number of dimensions as the speckle pattern."
        )

    Nk = np.sum(kernel)
    if Nk < 2:
        raise ValueError("kernel must cover at least two samples.")

    x = np.asarray(x, dtype=float)
    K = np.std(x) / np.mean(x)
    mu_x = scipy.signal.correlate(x, kernel, mode="valid") / Nk
    sum_sq = scipy.signal.correlate(x**2, kernel, mode="valid")
    var_x = np.maximum((sum_sq - Nk * mu_x**2) / (Nk - 1), 0)
    C = np.sqrt(var_x) / mu_x
    return C, K


def autocorrelation(x):
    xx = np.asarray(x, dtype=float)
    xx = xx - np.mean(xx)
    result = scipy.signal.correlate(xx, xx, mode="full")

    mx = np.max(result) or 1
    middle = tuple(slice(n - 1, None) for n in xx.shape)
    return result[middle] / mx


__all__ = ("local_contrast", "autocorrelation")
