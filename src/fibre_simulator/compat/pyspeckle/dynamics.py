"""MIT-licensed dynamic speckle generator from the pinned source."""

from __future__ import annotations

import numpy as np
import scipy.signal

from .helpers import _normalize_shape


def create_boiling_speckle(shape, pix_per_speckle, frames=None):
    dims = _normalize_shape(shape)

    if len(dims) != 2 or dims[0] != dims[1]:
        raise ValueError(
            "shape must be square and two dimensional, for example (128, 128)."
        )

    if pix_per_speckle < 2:
        raise ValueError(
            "pix_per_speckle must be at least 2 so the pupil can slide a full diameter."
        )

    M = dims[0]
    if frames is None:
        frames = M + 1
    if frames < 1 or frames > M + 1:
        raise ValueError(
            "frames must be between 1 and one more than the width of the pattern."
        )

    L = int(pix_per_speckle * M)

    u = np.linspace(-1, 1, M)
    X, Y = np.meshgrid(u, u, indexing="ij")
    pupil = (np.hypot(X, Y) <= 1).astype(float)
    smooth = np.array([[1, 4, 1], [4, 12, 4], [1, 4, 1]]) / 32
    pupil = scipy.signal.convolve2d(pupil, smooth, mode="same")

    phase = np.exp(2j * np.pi * np.random.rand(L, L))

    cube = np.empty((M, M, frames))
    for n in range(frames):
        window = np.zeros((L, L), dtype=complex)
        window[:M, n : n + M] = phase[:M, n : n + M] * pupil
        cube[:, :, n] = (abs(np.fft.fft2(window)) ** 2)[:M, :M]

    cube /= np.max(cube) or 1

    first = cube[:, :, 0].ravel()
    correlation = np.array(
        [
            np.corrcoef(first, cube[:, :, n].ravel())[0, 1]
            for n in range(frames)
        ]
    )

    lag = np.arange(frames) / M
    acf = (2 / np.pi) * (
        np.arccos(lag) - lag * np.sqrt(1 - lag**2)
    )
    return cube, correlation, acf**2


__all__ = ("create_boiling_speckle",)
