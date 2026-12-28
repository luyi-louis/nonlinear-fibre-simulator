"""Correlated Gaussian fields faithful to the pinned ``pyspeckle`` source."""

from __future__ import annotations

import numpy as np

from .helpers import _normalize_shape


def create_correlated(shape, mean, stdev, cl, correlation="gaussian"):
    dims = _normalize_shape(shape)

    if stdev < 0:
        raise ValueError("Standard deviation stdev must be non-negative.")

    if cl <= 0:
        raise ValueError("Correlation length cl must be positive.")

    if min(dims) <= 2 * cl:
        raise ValueError(
            "Every dimension must be at least twice the correlation length cl."
        )

    lcorrelation = correlation.lower()
    axes = [np.fft.fftfreq(n, d=1 / n) for n in dims]
    grid = np.meshgrid(*axes, indexing="ij")
    r = np.sqrt(sum(g**2 for g in grid))

    if lcorrelation == "gaussian":
        acf = np.exp(-((r / cl) ** 2))
    elif lcorrelation == "exponential":
        acf = np.exp(-r / cl)
    else:
        raise ValueError("correlation must be 'gaussian' or 'exponential'")

    psd = np.maximum(np.fft.fftn(acf).real, 0)
    white = np.fft.fftn(np.random.normal(size=dims))
    field = np.fft.ifftn(white * np.sqrt(psd)).real

    field -= field.mean()
    deviation = field.std() or 1
    return mean + stdev * field / deviation


def create_phase_screen(shape, sigma, cl, correlation="gaussian"):
    return create_correlated(
        shape, 0, sigma, cl, correlation=correlation
    )


__all__ = ("create_correlated", "create_phase_screen")
