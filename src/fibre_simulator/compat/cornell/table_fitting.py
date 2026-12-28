"""Literal ports of two small fits that Cornell MMTools applies to its tables.

GPL-v3 lineage.  Contract: docs/contracts/cornell-late-helpers.md.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from ._late_arithmetic import matrix, total
from .cross_sections import _smooth_sgolay_five


def _sum(values):
    return total(values, 0).item()


def _correlation(first, second):
    """Off-diagonal term of Octave's ``corrcoef``."""

    count = first.size
    first = first - _sum(first) / count
    second = second - _sum(second) / count
    spreads = [
        np.sqrt(_sum(item * item) / (count - 1)) for item in (first, second)
    ]
    return np.float64(np.dot(first, second) / (count - 1)) / (spreads[0] * spreads[1])


def line_fitting(x, y):
    """Fit ``y = p1 x + p2``; return ``[p1, p2]`` and a 2x2 correlation.

    The correlation is the one between ``y`` and the fitted line.  The source
    also plots both; nothing is drawn here.
    """

    x, y = matrix(x), matrix(y)
    if x.size != y.size:
        raise ValueError("polyfit: X and Y must have the same number of points")
    if x.dtype != np.float64 or y.dtype != np.float64 or x.size < 2:
        raise NotImplementedError("only two real points or more are ported")
    x, y = x.reshape(-1, order="F"), y.reshape(-1, order="F")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise NotImplementedError("only finite points are ported")
    if np.all(x == x[0]):
        raise NotImplementedError("points on one abscissa have no fitted line")
    basis = np.stack((x, np.ones_like(x)), axis=1)
    Q, R, order = linalg.qr(basis, mode="economic", pivoting=True)
    solved = linalg.solve_triangular(R, Q.T @ y)
    coefficients = np.empty(2)
    coefficients[order] = solved
    fitted = coefficients[0] * x + coefficients[1]
    with np.errstate(all="ignore"):
        link = _correlation(y, fitted)
    return coefficients.reshape(1, 2), np.array([[1.0, link], [link, 1.0]])


def smooth_cross_sections_legacy(data_wl, data_abs, data_emi):
    """Smooth the slopes of two measured sections twice and integrate them back.

    The slope between two points is set at the right one and the first slope is
    zero, so that the result lags by half a step.
    """

    # Rows work too: smooth() returns a column whatever it is given.
    wavelength, *sections = (
        np.asarray(item, dtype=float).reshape(-1, 1)
        for item in (data_wl, data_abs, data_emi)
    )
    steps = np.diff(wavelength, axis=0)
    smoothed = []
    for section in sections:
        slope = np.diff(section, axis=0) / steps
        for _ in range(2):
            slope = _smooth_sgolay_five(wavelength[1:, 0], slope)
        slope = np.concatenate(([[0.0]], slope))
        integral = 0.5 * np.add.accumulate(steps * (slope[1:] + slope[:-1]), axis=0)
        result = np.concatenate(([[0.0]], integral)) + section[0, 0]
        result[result < 0] = 0
        smoothed.append(result)
    return tuple(smoothed)


__all__ = ["line_fitting", "smooth_cross_sections_legacy"]
