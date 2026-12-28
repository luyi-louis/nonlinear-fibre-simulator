"""Literal port of Cornell MMTools' ``mySpline`` and ``myPchip``.

GPL-v3 lineage.  Contract: docs/contracts/cornell-high-order-interpolation.md.
The CUDA kernel ``mySpline.cu`` is followed step by step on the CPU, without
fused products: a real GPU may end on other last bits.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from ._late_arithmetic import LateHelperError, matrix, total

_LARGEST_INTEGER = 2147483647.0
_BLOCK = 4096  # query points treated together
_power = np.frompyfunc(math.pow, 2, 1)


# --------------------------------- the kernel ---------------------------------
def _locate(x0, target):
    """Binary search of the kernel: ``(lower, None)`` or ``(None, node)``."""

    first, last = 0, len(x0) - 1
    if target > x0[last]:
        return last - 1, None
    if target < x0[first]:
        return first, None
    if target == x0[first]:
        return None, first
    if target == x0[last]:
        return None, last
    while True:
        middle = (first + last) // 2
        value = x0[middle]
        if value > target:
            if target > x0[middle - 1]:
                return middle - 1, None
            if target == x0[middle - 1]:
                return None, middle - 1
            last = middle
        elif value < target:
            if target < x0[middle + 1]:
                return middle, None
            if target == x0[middle + 1]:
                return None, middle + 1
            first = middle
        else:  # equal, or not a number
            return None, middle


def _whole(values):
    """Store a double in an ``int`` as a GPU does: towards zero, clamped."""

    return np.where(np.isnan(values), 0.0,
                    np.minimum(np.trunc(values), _LARGEST_INTEGER))


def _eliminate(system, size):
    """Gaussian elimination; the pivot is compared with its whole part only."""

    rows = np.arange(len(system))
    for k in range(size):
        best = np.full(len(system), k)
        largest = _whole(np.abs(system[:, k, k]))
        for i in range(k + 1, size):
            candidate = np.abs(system[:, i, k])
            larger = candidate > largest
            largest = np.where(larger, _whole(candidate), largest)
            best[larger] = i
        kept = system[rows, best].copy()
        system[rows, best] = system[:, k]
        system[:, k] = kept
        for i in range(k + 1, size):
            factor = system[:, i, k] / system[:, k, k]
            system[:, i, k + 1:] -= system[:, k, k + 1:] * factor[:, None]
            system[:, i, k] = 0
    unknowns = np.empty((len(system), size, system.shape[2] - size))
    for i in reversed(range(size)):
        value = system[:, i, size:].copy()
        for j in range(i + 1, size):
            value -= system[:, i, j, None] * unknowns[:, j]
        unknowns[:, i] = value / system[:, i, i, None]
    return unknowns


def _polynomial(target, width, lower, upper):
    """Match values and derivatives at both ends of an interval, then evaluate.

    ``lower`` and ``upper``: (points, derivative, column).
    """

    order = lower.shape[1] - 1
    size = 2 * (order + 1)
    system = np.zeros((len(target), size, size + lower.shape[2]))
    # Compilers, the shipped PTX included, turn the constant square into a
    # product; every other power, and the squares of the final sum, stay calls.
    powers = [
        width * width if exponent == 2 else _power(width, float(exponent)).astype(float)
        for exponent in range(size)
    ]
    for row in range(order + 1):
        derivative = order - row
        for column in range(size - derivative):
            degree = size - 1 - column
            system[:, row, column] = (
                math.perm(degree, derivative) * powers[degree - derivative])
        system[:, order + 1 + row, size - 1 - derivative] = math.factorial(derivative)
        system[:, row, size:] = upper[:, derivative]
        system[:, order + 1 + row, size:] = lower[:, derivative]
    unknowns = _eliminate(system, size)
    result = np.zeros((len(target), lower.shape[2]))
    for i in range(size):
        result += unknowns[:, i] * _power(
            target, float(size - 1 - i)).astype(float)[:, None]
    return result


@np.errstate(all="ignore")
def _kernel(x0, tables, x):
    """``tables``: (point, derivative, real column); one row per query."""

    order = tables.shape[1] - 1
    nodes, queries = x0.tolist(), x.tolist()
    places = [_locate(nodes, value) for value in queries]
    result = np.zeros((x.size, tables.shape[2]))
    exact = [k for k, (_, node) in enumerate(places) if node is not None]
    if exact:
        result[exact] = tables[[places[k][1] for k in exact], 0]
    between = np.array(
        [k for k, (_, node) in enumerate(places) if node is None], dtype=int)
    if not 1 <= order <= 6:  # the kernel has no branch: nothing is written
        return result
    for start in range(0, between.size, _BLOCK):
        chosen = between[start:start + _BLOCK]
        lower = np.array([places[k][0] for k in chosen])
        result[chosen] = _polynomial(
            x[chosen] - x0[lower], x0[lower + 1] - x0[lower],
            tables[lower], tables[lower + 1],
        )
    return result


# ------------------------------- both functions -------------------------------
def _column(value, name):
    value = np.asarray(value, dtype=float)
    if value.ndim > 1 and value.size != max(value.shape):
        raise ValueError(f"{name} must be a vector")
    return value.reshape(-1)


def _parts(y0):
    """Real and imaginary parts as neighbouring real columns."""

    y0 = np.asarray(y0)
    y0 = y0.reshape(-1, 1) if y0.ndim == 1 else matrix(y0)
    if y0.ndim > 2:
        raise NotImplementedError("only one or two axes are ported")
    parts = np.empty((len(y0), 2 * y0.shape[1]))
    parts[:, 0::2], parts[:, 1::2] = y0.real, y0.imag
    return parts


def _joined(parts):
    result = np.empty((len(parts), parts.shape[1] // 2), dtype=complex)
    result.real, result.imag = parts[:, 0::2], parts[:, 1::2]
    return result


_CENTRAL = {
    1: (-1 / 2, 0, 1 / 2),
    2: (1, -2, 1),
    3: (-1 / 2, 1, 0, -1, 1 / 2),
    4: (1, -4, 6, -4, 1),
    5: (-1 / 2, 2, -5 / 2, 0, 5 / 2, -2, 1 / 2),
    6: (1, -6, 15, -20, 15, -6, 1),
}


def mySpline(x0, y0, x, smooth_order, cuda_dir_path=None):
    """Interpolate on even abscissae with central-difference derivatives.

    One, two or three points are dropped at each end; the polynomial of the
    last interval is prolonged over them and beyond.
    """

    x0, x, y0 = _column(x0, "x0"), _column(x, "x"), _parts(y0)
    steps = np.diff(x0)
    if abs(np.max(steps) / np.min(steps)) > 1.01:
        raise LateHelperError(
            "mySpline:x0Error",
            "x0 needs to be an equally-spaced monotonically-varying array.",
        )
    if smooth_order not in _CENTRAL:
        raise UnboundLocalError("'num_x0_interp' undefined")
    order = int(smooth_order)
    edge = (order + 1) // 2
    if x0.size - 2 * edge < 2:
        raise NotImplementedError("too few points are left once the ends are dropped")
    if len(y0) != x0.size:
        raise ValueError("x0 and y0 need as many rows")
    step = total(steps, 0).item() / steps.size
    tables = [y0[edge:x0.size - edge]]
    for derivative in range(1, order + 1):
        weights = _CENTRAL[derivative]
        reach = len(weights) // 2
        slope = 0
        for shift, weight in enumerate(weights):
            term = weight * y0[shift:len(y0) - 2 * reach + shift]
            slope = term if shift == 0 else slope + term
        slope = slope / math.pow(step, derivative)
        cut = edge - reach
        tables.append(slope[cut:len(slope) - cut])
    return _joined(_kernel(
        x0[edge:x0.size - edge], np.stack(tables, axis=1), x))


@np.errstate(all="ignore")
def myPchip(x0, y0, x, smooth_order, cuda_dir_path=None):
    """Interpolate with shape-preserving derivatives of successive orders.

    The last derivative is the slope of the interval before the last one.
    Outside the points, the usual cubic ``pchip`` is prolonged.
    """

    x0, x, y0 = _column(x0, "x0"), _column(x, "x"), _parts(y0)
    if len(y0) != x0.size or x0.size < 3:
        raise ValueError("x0 and y0 need as many rows, three at least")
    steps = np.diff(x0)
    if not np.all(steps > 0):
        raise NotImplementedError("only increasing abscissae are ported")
    tables = [y0]
    for _ in range(int(smooth_order)):
        slope = np.diff(tables[-1], axis=0) / steps[:, None]
        before, after = slope[:-1], slope[1:]
        mean = 2 * before * after / (before + after)
        mean[before * after <= 0] = 0
        tables.append(np.concatenate((before[:1], mean, before[-1:])))
    result = _kernel(x0, np.stack(tables, axis=1), x)
    outside = (x < x0[0]) | (x > x0[-1])
    if np.any(outside):
        result[outside] = PchipInterpolator(x0, y0, extrapolate=True)(x[outside])
    return _joined(result)


__all__ = ["myPchip", "mySpline"]
