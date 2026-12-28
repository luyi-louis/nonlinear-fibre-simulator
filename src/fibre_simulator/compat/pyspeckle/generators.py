"""Base speckle generators faithful to the pinned ``pyspeckle`` source."""

from __future__ import annotations

import numpy as np

from .helpers import (
    _create_mask,
    _create_mask_3D,
    _normalize_shape,
    _validate_speckle,
)


def _speckle_from_mask(mask, dims, polarization=1):
    if polarization < 1:
        y1 = _speckle_from_mask(mask, dims, polarization=1)
        y2 = _speckle_from_mask(mask, dims, polarization=1)
        return (
            0.5 * (1 + polarization) * y1
            + 0.5 * (1 - polarization) * y2
        )

    phase = 2 * np.pi * np.random.rand(*mask.shape)
    x = np.exp(1j * phase) * mask
    x = np.fft.fftshift(np.fft.fftn(x))
    x = abs(x) ** 2
    y = x[tuple(slice(None, n) for n in dims)]
    ymax = np.max(y) or 1
    return y / ymax


def create_exponential(
    shape,
    pix_per_speckle,
    alpha=None,
    beta=None,
    aperture=None,
    polarization=1,
):
    dims = _normalize_shape(shape)
    ndim = len(dims)
    _validate_speckle(pix_per_speckle, polarization)

    if ndim == 1 and (
        alpha is not None or beta is not None or aperture is not None
    ):
        raise ValueError(
            "alpha, beta, and aperture do not apply in one dimension."
        )

    if ndim == 2 and beta is not None:
        raise ValueError("beta does not apply in two dimensions; use alpha.")

    if alpha is None:
        alpha = 1
    if beta is None:
        beta = 1

    M = max(dims)
    radii = [int(M / 2), int(alpha * M / 2), int(beta * M / 2)][:ndim]

    if min(radii) < 1:
        raise ValueError(
            "shape, alpha, and beta must give radii of at least one pixel."
        )

    L = int(pix_per_speckle * 2 * max(radii))

    if ndim == 1:
        mask = np.zeros(L, dtype=bool)
        mask[: 2 * radii[0]] = True
    elif ndim == 2:
        mask = _create_mask(L, *radii, shape=aperture or "ellipse")
    else:
        mask = _create_mask_3D(
            L, *radii, shape=aperture or "ellipsoid"
        )

    return _speckle_from_mask(mask, dims, polarization)


def create_from_aperture(aperture, shape, polarization=1):
    aperture = np.asarray(aperture)
    dims = _normalize_shape(shape)

    if polarization < 0 or polarization > 1:
        raise ValueError("bad polarization. It must be 0 <= polarization <= 1.")

    if aperture.ndim != len(dims):
        raise ValueError(
            "aperture must have the same number of dimensions as the requested shape."
        )

    if len(set(aperture.shape)) != 1:
        raise ValueError("aperture must be the same length along every axis.")

    if any(n > a for n, a in zip(dims, aperture.shape)):
        raise ValueError(
            "the requested shape must fit inside the aperture array."
        )

    if not np.any(aperture):
        raise ValueError("aperture is empty; nothing is illuminated.")

    return _speckle_from_mask(aperture, dims, polarization)


def create_unpolarized(
    shape, pix_per_speckle, alpha=None, beta=None, aperture=None
):
    return create_exponential(
        shape,
        pix_per_speckle,
        alpha=alpha,
        beta=beta,
        aperture=aperture,
        polarization=0,
    )


__all__ = (
    "create_exponential",
    "create_unpolarized",
    "create_from_aperture",
)
