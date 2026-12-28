"""OCT speckle generation from the MIT-licensed ``pyspeckle`` core."""

from __future__ import annotations

import numpy as np

from .generators import create_exponential
from .helpers import _normalize_shape, _validate_speckle


def create_oct_speckle(
    shape, pix_per_speckle, mua=2, musp=30, dz=1 / 300
):
    dims = _normalize_shape(shape)
    _validate_speckle(pix_per_speckle, 1)

    if len(dims) != 2:
        raise ValueError(
            "an OCT image is depth by width, so shape must have two dimensions."
        )

    if mua < 0 or musp < 0:
        raise ValueError("mua and musp must not be negative.")

    if dz <= 0:
        raise ValueError("dz must be positive.")

    rows = dims[0]
    surface = create_exponential(dims, pix_per_speckle)
    deep = create_exponential(dims, pix_per_speckle)
    deep = deep * (np.mean(surface) / np.mean(deep))

    polarization = 1 - np.arange(rows) / (rows - 1)
    p = polarization[:, np.newaxis]
    image = 0.5 * (1 + p) * surface + 0.5 * (1 - p) * deep

    depth = np.arange(rows) * dz
    mu_eff = np.sqrt(3 * mua * (mua + musp))
    image *= np.exp(-mu_eff * depth)[:, np.newaxis]

    contrast = np.sqrt((1 + polarization**2) / 2)
    return image, depth, contrast


__all__ = ("create_oct_speckle",)
