"""Literal readers of Cornell MMTools' rare-earth cross-section tables.

GPL-v3 lineage.  Contract: docs/contracts/cornell-population-gain.md.
The tables are never copied here: every reader takes the path of a file.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from ._octave_elementwise import real_exponential
from ._step_arithmetic import log


def _first_coefficient_weights(offset):
    """Weights giving the first unknown of ``[1 q q^2 q^3] \\ y`` for each row.

    ``offset`` holds one five-point window ``q`` per row.  MATLAB divides by
    column-pivoted QR and gives a zero coefficient to every column whose
    diagonal is below ``5 eps |R11|``: with abscissae in metres only
    ``[1 q]`` survives, hence a straight line.  LAPACK is called window by
    window, as the assistance of the bench does under Octave: last bits agree.
    """

    weights = np.zeros((len(offset), 5))
    for row, q in enumerate(offset):
        basis, triangle, order = linalg.qr(
            np.asfortranarray(np.column_stack((np.ones(5), q, q * q, q * q * q))),
            mode="economic", pivoting=True, check_finite=False)
        pivot = np.abs(np.diag(triangle))
        largest = pivot[0]
        kept = np.arange(np.sum(pivot > 5 * np.finfo(float).eps * largest))
        unknowns = linalg.lapack.dtrtrs(
            np.asfortranarray(triangle[np.ix_(kept, kept)]),
            np.asfortranarray(basis[:, kept].T))[0]
        weights[row] = (order[kept] == 0).astype(float) @ unknowns
    return weights


def _smooth_sgolay_five(abscissae, columns):
    """MATLAB's ``smooth(x, y, 5, 'sgolay', 3)`` for each column of ``columns``.

    Evenly spaced abscissae, to rounding, get a local cubic on the positions;
    any other spacing gets the ill-scaled division of the function above.  The
    windows are clamped at both ends.  Rules and evidence: see the contract.
    """

    count = abscissae.size
    if count < 5:
        raise ValueError("the smoothing window needs five table rows")
    if np.any(np.isnan(columns)) or not np.all(np.diff(abscissae) > 0):
        raise NotImplementedError("only complete, increasing tables are ported")
    index = np.arange(count)
    window = np.clip(index - 2, 0, count - 5)[:, None] + np.arange(5)
    limit = np.finfo(float).eps * max(abs(abscissae[0]), abs(abscissae[-1]))
    if np.all(np.abs(np.diff(np.diff(abscissae))) <= limit):
        basis = linalg.qr(
            np.asfortranarray(np.arange(-2.0, 3.0)[:, None] ** np.arange(4)),
            mode="economic")[0]
        projection = np.array([row @ basis.T for row in basis])
        weights = projection[index - window[:, 0]]
    else:
        offset = abscissae[window] - abscissae[:, None]
        weights = _first_coefficient_weights(offset)
    return np.sum(weights[:, :, None] * columns[window], axis=1)


def smooth_cross_sections(data_wl, *sections):
    """Smooth each measured section and clip negative values to zero."""

    if not sections:
        return ()
    columns = np.stack(
        [np.asarray(s, dtype=float).reshape(-1) for s in sections], axis=1
    )
    values = _smooth_sgolay_five(
        np.asarray(data_wl, dtype=float).reshape(-1), columns
    )
    values[values < 0] = 0
    return tuple(values[:, [k]] for k in range(values.shape[1]))


def _edge_slope(near, far, first, second):
    """Slope at one end of the table: PCHIM's three-point formula, kept monotonic."""

    both = near + far
    slope = (near + both) / both * first + (-near / both) * second
    if np.sign(slope) * np.sign(first) <= 0:
        return 0.0
    if np.sign(first) * np.sign(second) < 0 and abs(slope) > abs(3.0 * first):
        return 3.0 * first
    return slope


def _interpolated(abscissae, section, wanted):
    """``interp1(abscissae, section, wanted, "pchip")``, operation by operation.

    SciPy gives the same cubic with other last bits: Octave takes the slopes from
    SLATEC's PCHIM and evaluates its coefficients by Horner's rule.
    """

    step = np.diff(abscissae)
    chord = np.diff(section) / step
    if chord.size < 2:
        slope = np.repeat(chord, 2)
    else:
        before, after = chord[:-1], chord[1:]
        both = step[:-1] + step[1:]
        three = both * 3.0
        with np.errstate(all="ignore"):
            large = np.maximum(np.abs(before), np.abs(after))
            small = np.minimum(np.abs(before), np.abs(after))
            inner = small / (
                (both + step[:-1]) / three * (before / large)
                + (both + step[1:]) / three * (after / large)
            )
        inner = np.where(np.sign(before) * np.sign(after) > 0, inner, 0.0)
        slope = np.concatenate((
            [_edge_slope(step[0], step[1], chord[0], chord[1])], inner,
            [_edge_slope(step[-1], step[-2], chord[-1], chord[-2])],
        ))
    left = (slope[:-1] - chord) / step
    cubic = left + (slope[1:] - chord) / step
    square = -cubic - left
    cubic = cubic / step
    place = np.searchsorted(abscissae, wanted, side="right") - 1
    place = np.clip(place, 0, abscissae.size - 2)
    offset = wanted - abscissae[place]
    return (
        (cubic[place] * offset + square[place]) * offset + slope[place]
    ) * offset + section[place]


def _exponential_decay(x_edge, A, B, x):
    if A == 0:
        y = np.zeros(x.shape)
    elif B == 0:
        # The source anchors a flat edge at an arbitrary 1 um point.
        b = 1e-6
        pma = log(A) / (x_edge - b)
        y = real_exponential(pma * (x - b))
    else:
        pma = B / A
        b = x_edge - A * log(A) / B
        y = real_exponential(pma * (x - b))
    return y * real_exponential(-np.abs(x - x_edge) / 5e-8)


def _read(filename, lam, count):
    """Shared body of the five native readers, identical but for ``count``."""

    lam = np.asarray(lam, dtype=float).reshape(-1)
    order = np.argsort(lam, kind="stable")
    ordered = lam[order]
    table = np.loadtxt(filename, delimiter=",", usecols=range(count + 1), ndmin=2)
    raw = table[:, 0]
    sections = smooth_cross_sections(raw, *table[:, 1:].T)
    inside = (ordered <= raw[-1]) & (ordered >= raw[0])
    left, right = ordered < raw[0], ordered > raw[-1]
    results = []
    for section in sections:
        section = section[:, 0]
        values = np.zeros(ordered.shape)
        values[inside] = _interpolated(raw, section, ordered[inside])
        with np.errstate(all="ignore"):
            slope = (section[1] - section[0]) / (raw[1] - raw[0])
            values[left] = _exponential_decay(
                raw[0], section[0], max(0, slope), ordered[left]
            )
            slope = (section[-1] - section[-2]) / (raw[-1] - raw[-2])
            values[right] = _exponential_decay(
                raw[-1], section[-1], min(0, slope), ordered[right]
            )
        restored = np.empty(lam.shape)
        restored[order] = values
        results.append(restored.reshape(-1, 1))
    return tuple(results)


def read_cross_sections_2levels(filename, lam):
    """Return ``absorption, emission`` in m^2 at wavelengths ``lam`` in m."""

    return _read(filename, lam, 2)


def read_cross_sections_Er(filename, lam):
    """Return GSA08..GSA01, ESA15, ESA26, ESA12, ESA23, emi10, emi21, emi32."""

    return _read(filename, lam, 15)


def read_cross_sections_Ho(filename, lam):
    """Return GSA04..GSA01, ESA14, emi10."""

    return _read(filename, lam, 6)


def read_cross_sections_Nd(filename, lam):
    """Return GSA011..GSA03, ESA49, emi40, emi41, emi42."""

    return _read(filename, lam, 13)


def read_cross_sections_Tm(filename, lam):
    """Return GSA05..GSA01, ESA14, ESA35, ESA13, ESA23, emi50..emi32."""

    return _read(filename, lam, 14)


__all__ = [
    "read_cross_sections_2levels",
    "read_cross_sections_Er",
    "read_cross_sections_Ho",
    "read_cross_sections_Nd",
    "read_cross_sections_Tm",
    "smooth_cross_sections",
]
