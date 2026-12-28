"""Literal port of the D4-sigma helper shipped with two Cornell MMTools examples.

GPL-v3 lineage.  Contract: docs/contracts/cornell-late-helpers.md.
Not the thresholded function of BuildFiber, which is in ``beam_metrics``.
"""

from __future__ import annotations

import numpy as np

from ._late_arithmetic import matrix, total


def _sum(values):
    return total(total(values, 0), 1).item()


def calcMFD(image):
    """Return the two D4-sigma diameters, in pixels, and the centred axes."""

    image = matrix(image)
    if image.ndim != 2 or image.dtype != np.float64:
        raise NotImplementedError("only a real double image is ported")
    rows, columns = image.shape
    x = -columns / 2 + np.arange(columns).reshape(1, -1)
    y = -rows / 2 + np.arange(rows).reshape(-1, 1)
    weight = image * image
    with np.errstate(all="ignore"):
        denominator = np.float64(_sum(weight))
        x_centre = _sum(x * weight) / denominator
        y_centre = _sum(y * weight) / denominator
        x, y = x - x_centre, y - y_centre
        diameters = [
            4 * np.sqrt(_sum(offset * offset * weight) / denominator)
            for offset in (x, y)
        ]
    return diameters[0], diameters[1], x, y


__all__ = ["calcMFD"]
