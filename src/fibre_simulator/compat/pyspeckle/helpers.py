"""Internal deterministic helpers from the pinned ``pyspeckle`` core."""

from __future__ import annotations

import numpy as np


def _create_mask(M, x_radius, y_radius, shape="ellipse"):
    if M < 2 * max(x_radius, y_radius):
        raise ValueError("Array size M must be at least twice the radius.")

    Y, X = np.ogrid[:M, :M]
    lshape = shape.lower()

    if lshape in ("rectangle", "square"):
        mask1 = X < 2 * x_radius
        mask2 = Y < 2 * y_radius
        mask = np.logical_and(mask2, mask1)
    elif lshape == "annulus":
        rmax = max(x_radius, y_radius)
        rmin = min(x_radius, y_radius)
        dist1 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2) / rmax
        mask1 = dist1 <= 1
        dist2 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2) / rmin
        mask2 = dist2 > 1
        mask = np.logical_and(mask2, mask1)
    elif lshape == "ellipse":
        dist = np.sqrt(
            (X - x_radius) ** 2 / x_radius**2
            + (Y - y_radius) ** 2 / y_radius**2
        )
        mask = dist <= 1
    else:
        raise ValueError("shape must be 'ellipse', 'rectangle', or 'annulus'")

    return mask


def _create_mask_3D(
    M, x_radius, y_radius, z_radius, shape="ellipsoid"
):
    if M < 2 * max(x_radius, y_radius, z_radius):
        raise ValueError("Array size M must be at least twice the radius.")

    X, Y, Z = np.ogrid[:M, :M, :M]
    lshape = shape.lower()

    if lshape == "cube":
        dist = (
            np.floor(X / x_radius / 2)
            + np.floor(Y / y_radius / 2)
            + np.floor(Z / z_radius / 2)
        )
        mask = dist < 1
    elif lshape == "shell":
        rmax = max(x_radius, y_radius, z_radius)
        rmin = min(x_radius, y_radius, z_radius)
        dist1 = np.sqrt(
            (X - rmax) ** 2 + (Y - rmax) ** 2 + (Z - rmax) ** 2
        ) / rmax
        mask1 = dist1 < 1
        dist2 = np.sqrt(
            (X - rmax) ** 2 + (Y - rmax) ** 2 + (Z - rmax) ** 2
        ) / rmin
        mask2 = dist2 > 1
        mask = np.logical_and(mask2, mask1)
    elif lshape == "ellipsoid":
        dist = np.sqrt(
            (X - x_radius) ** 2 / x_radius**2
            + (Y - y_radius) ** 2 / y_radius**2
            + (Z - z_radius) ** 2 / z_radius**2
        )
        mask = dist <= 1
    else:
        raise ValueError("shape must be 'cube', 'shell', or 'ellipsoid'")

    return mask


def _validate_speckle(pix_per_speckle, polarization):
    if polarization < 0 or polarization > 1:
        raise ValueError("bad polarization. It must be 0 <= polarization <= 1.")

    if pix_per_speckle < 1:
        raise ValueError("pix_per_speckle must be at least 1.")


def _normalize_shape(shape):
    dims = (shape,) if np.isscalar(shape) else tuple(shape)

    if len(dims) not in (1, 2, 3):
        raise ValueError("shape must describe 1, 2, or 3 dimensions.")

    if min(dims) < 2:
        raise ValueError("every dimension must be at least 2 pixels.")

    return dims


def _sqrt_matrix(x):
    mx = np.max(x) or 1
    y = 255 * np.sqrt(x / mx)
    return y.astype(int)


__all__ = ()
