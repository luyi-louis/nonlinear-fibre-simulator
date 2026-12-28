"""Literal port of Cornell MMTools' parallel trust-region solver (CPU).

GPL-v3 lineage.  Contract: docs/contracts/cornell-population-gain.md.
Arrays keep the native axes: (levels, 1, Nx, Ny, 1, 1, 1, planes).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import linalg

from ._late_arithmetic import total


def _eight(value):
    """View an array with its implicit trailing singleton axes."""

    array = np.asarray(value)
    if array.ndim > 8:
        raise ValueError("the trust-region solver takes at most eight axes")
    if array.ndim < 2:
        array = array.reshape(-1, 1)
    return array.reshape(array.shape + (1,) * (8 - array.ndim))


def _pages_first(array):
    """Order the pages as MATLAB does: Nx fastest, planes last.

    Each page keeps the native memory order, so BLAS runs the same kernel.
    """

    rows, columns = array.shape[:2]
    pages = np.asfortranarray(array).reshape(rows, columns, -1, order="F")
    return np.moveaxis(pages, 2, 0)


def _pages_last(pages, shape):
    return np.moveaxis(pages, 0, 2).reshape(shape, order="F")


def _native_order(pages):
    """Store each page by columns, as the source does before a product."""

    return np.moveaxis(np.asfortranarray(np.moveaxis(pages, 0, 2)), 2, 0)


def _transposed(pages):
    """``pagetranspose``; one page stays a view, as in the product ``J.'*F``."""

    swapped = np.swapaxes(pages, 1, 2)
    return swapped if pages.shape[0] == 1 else _native_order(swapped)


def _warn_if_singular(rcond):
    if not 1 + rcond > 1:  # NaN included
        warnings.warn(
            "matrix singular to machine precision", RuntimeWarning, stacklevel=9)


def _divide(matrix, target):
    """One page of ``matrix \\ target`` as Octave 8.4.0 computes it.

    A doubtful triangular or LU page is solved all the same, after a warning.  A
    doubtful Cholesky page warns, then starts again by LU, which may warn too.  Only
    a zero pivot leads to minimum-norm least squares; MATLAB has no such case.
    """

    lapack = linalg.lapack
    diagonal = np.diagonal(matrix)
    lower, upper = np.tril(matrix, -1), np.triu(matrix, 1)
    if np.all(diagonal != 0) and not (np.any(lower) and np.any(upper)):
        below = bool(np.any(lower))
        # SciPy has no dtrcon; the exact number replaces LAPACK's estimate of it.
        inverse = lapack.dtrtri(matrix, lower=below)[0]
        norms = [np.max(np.sum(np.abs(array), axis=0)) for array in (matrix, inverse)]
        _warn_if_singular(1 / (norms[0] * norms[1]))
        return lapack.dtrtrs(matrix, target, lower=below)[0]
    symmetric = (
        np.all(diagonal > 0) and np.array_equal(matrix, matrix.T)
        and np.all(lower**2 < np.outer(diagonal, diagonal))
    )
    sums = np.sum(np.abs(matrix), axis=0)
    if not np.all(np.isfinite(sums)):
        norm = sums[~np.isfinite(sums)][0]  # the first such column decides
        for _ in range(2 if symmetric else 1):
            _warn_if_singular(0.0)
        return np.full(target.shape, np.nan if np.isnan(norm) else 0.0)
    norm = np.max(sums)
    if symmetric:
        factor, info = lapack.dpotrf(matrix, lower=True, clean=False)
        if info == 0:
            rcond = lapack.dpocon(factor, norm, uplo="L")[0]
            if 1 + rcond > 1:
                return lapack.dpotrs(factor, target, lower=True)[0]
            _warn_if_singular(rcond)
    factors, pivots, info = lapack.dgetrf(matrix)
    if info == 0:
        _warn_if_singular(lapack.dgecon(factors, norm)[0])
        return lapack.dgetrs(factors, pivots, target)[0]
    _warn_if_singular(0.0)
    return linalg.lstsq(
        matrix, target, cond=-1.0, lapack_driver="gelsd", check_finite=False)[0]


def _divide_pages(matrices, targets):
    """``_divide`` on every page; only special pages need the page-wise path.

    The exact reciprocal condition number never exceeds Octave's estimate, so
    a page far above rounding here cannot be one Octave calls singular.
    """

    def one_by_one(pages):
        return [_divide(matrices[page], targets[page]) for page in pages]

    count, size = matrices.shape[:2]
    if count == 1:
        return np.stack(one_by_one([0]))
    try:
        inverses = np.linalg.inv(matrices)
        solutions = np.linalg.solve(matrices, targets)
    except np.linalg.LinAlgError:  # one exactly singular page stops the batch
        return np.stack(one_by_one(range(count)))
    norms = [
        np.max(np.sum(np.abs(array), axis=1), axis=1) for array in (matrices, inverses)
    ]
    # A triangular or symmetric page has its own factorisation.
    entries = matrices != 0
    special = np.all(matrices == np.swapaxes(matrices, 1, 2), axis=(1, 2))
    for triangle in (np.tril, np.triu):
        outside = triangle(np.ones((size, size), dtype=bool), 1 if triangle is np.triu else -1)
        special |= ~np.any(entries & outside, axis=(1, 2))
    chosen = np.flatnonzero(special | ~(norms[0] * norms[1] < 1e14))
    if chosen.size:
        solutions[chosen] = one_by_one(chosen)
    return solutions


def _norm_squared(F, x):
    return total(np.abs(_eight(F(x))) ** 2, axis=0)


def _dogleg(F, J, x0, radius, planes, x_total):
    jacobian = _eight(J(x0))
    if x0.shape[7] != planes:
        x0 = np.tile(x0, (1,) * 7 + (planes,))
    levels = x0.shape[0]
    grid = x0.shape[2:4]
    shape = (levels, 1, *grid, 1, 1, 1, planes)

    # One page per spatial point and plane; every page is an independent problem.
    full = np.broadcast_to(jacobian, (*jacobian.shape[:2], *shape[2:]))
    residual_shape = (jacobian.shape[0], *shape[1:])
    Jx = _pages_first(full)
    Fx = _pages_first(np.broadcast_to(_eight(F(x0)), residual_shape))
    transposed = _transposed(Jx)
    g = transposed @ Fx
    H = _native_order(transposed @ Jx)

    # MATLAB's max skips NaN, hence fmax here and below.
    scaling = np.fmax.reduce(H, axis=1, keepdims=True)
    scaled = H / scaling
    pB = -_divide_pages(scaled, g)
    pB = pB / np.swapaxes(scaling, 1, 2)
    norm_pB = np.sqrt(total(np.abs(pB) ** 2, axis=1))
    pU = -total(g**2, axis=1) / total(
        g * (H @ g), axis=1
    ) * g
    norm_pU = np.sqrt(total(np.abs(pU) ** 2, axis=1))

    R = _pages_first(np.broadcast_to(radius, (1, 1, *shape[2:])))
    inside = norm_pB <= R
    steepest = ~inside & (norm_pU >= R)
    between = ~inside & ~steepest
    dx = np.where(inside, pB, 0.0)
    model = np.zeros(norm_pB.shape)

    def predicted():
        page = _pages_first(np.broadcast_to(_eight(F(x0)), residual_shape))
        return total(np.abs(page + Jx @ dx) ** 2, axis=1)

    if np.any(steepest):
        dx = np.where(steepest, R * pU / norm_pU, dx)
        model = np.where(steepest, predicted(), model)
    if np.any(between):
        a = total((pB - pU) ** 2, axis=1)
        b = 2 * total(pU * (pB - pU), axis=1)
        c = total(pU**2, axis=1) - R**2
        tau = (-b + np.sqrt(np.where(between, b**2 - 4 * a * c, 0))) / 2 / a + 1
        dx = np.where(between, pU + (tau - 1) * (pB - pU), dx)
        model = np.where(between, predicted(), model)

    x = x0 + _pages_last(dx, shape)
    x[x < 0] = 0
    sum_x = total(x, axis=0)
    # As in the source: a mask with one entry per page indexes x linearly, so it
    # reaches the first entries of x instead of the offending columns.
    over = np.flatnonzero((sum_x > x_total).ravel(order="F"))
    if over.size:
        flat = x.ravel(order="F")
        totals = np.asarray(x_total).ravel(order="F")
        flat[over] = flat[over] * totals[over] / sum_x.ravel(order="F")[over]
        x = flat.reshape(x.shape, order="F")
    return x, _pages_last(model, (1, 1, *shape[2:]))


def _run(F, J, x0, N, e, planes, x_total):
    x_total = np.tile(_eight(x_total), (1,) * 7 + (planes,))
    smallest = np.fmax.reduce(x_total, axis=None) / 1e4
    mu = 0.2
    max_iterations = 10
    grid = x0.shape[2:4]
    memory = np.zeros(max_iterations + 1, dtype=int)
    xk = xk1 = x0
    etak = [0.2, 0.0, 0.0]
    norm = np.sqrt(_norm_squared(F, x0))
    dk = norm
    history = np.zeros((max_iterations + 1, 1, *grid, 1, 1, 1, planes))
    history[0] = np.sqrt(_norm_squared(F, x0))[0]
    for k in range(max_iterations):
        if not (np.any(history[k] >= e) and np.any(dk > smallest)):
            return xk, True
        ratio = np.zeros((1, 1, *grid, 1, 1, 1, planes))
        while (
            np.any(ratio < mu)
            and np.any(np.sqrt(_norm_squared(F, xk1)) >= e)
            and np.any(dk > smallest)
        ):
            xk1, model = _dogleg(F, J, xk, dk, planes, x_total)
            squared = history[k : k + 1] ** 2
            ratio = (squared - _norm_squared(F, xk1)) / (squared - model)
            if np.any(ratio < mu):
                dk = 0.5 * dk
        xk = xk1
        history[k + 1] = np.sqrt(_norm_squared(F, xk1))[0]
        if k == 0:
            etak[1] = etak[0] / 2
        elif k == 1:
            etak[2] = (etak[0] + etak[1]) / 2
        else:
            etak = [etak[1], etak[2], 0.0]
            etak[2] = (etak[0] + etak[1]) / 2
        memory[k + 1] = min(memory[k] + 1, int(N))
        largest = np.fmax.reduce(
            history[k + 1 - memory[k] : k + 2], axis=0, keepdims=True
        )
        radius = etak[2] * largest + (1 - etak[2]) * history[k + 1 : k + 2]
        dk = np.fmax(radius, dk)
    return xk, False


@np.errstate(all="ignore")
def myTrustRegion(F, J, x0, N, e, M, x_total, gpu_yes=False):
    """Solve ``F(x) = 0`` for every page together; never reports a failure."""

    if np.any(gpu_yes):
        raise NotImplementedError("CUDA execution is outside this port")
    x0 = _eight(np.array(x0, dtype=float))
    planes = int(np.asarray(M).item())
    for _ in range(5):
        x0, success = _run(F, J, x0, N, e, planes, x_total)
        if success:
            break
    return x0


__all__ = ["myTrustRegion"]
