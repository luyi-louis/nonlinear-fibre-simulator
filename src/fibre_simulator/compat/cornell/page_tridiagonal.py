"""Literal ports of Cornell MMTools' page-wise Householder and QR trials.

GPL-v3 lineage; ``testHessHouseholder`` is by Brian Moore (2012), modified.
Contract: docs/contracts/cornell-page-tridiagonal.md.
Pages are the third axis.  No function shipped by Cornell calls these.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from ._late_arithmetic import matrix, modulus, pages, power, total
from ._octave_elementwise import real_power
from ._octave_rounding import narrowed, product, quotient

_SYMMETRY_TOLERANCE = 1e-8
_DEFLATION_TOLERANCE = 1e-10
_MOST_TURNS = 10_000


# --------------------------------- products ---------------------------------
def _times(left, right):
    """``left*right`` for two matrices, through the BLAS calls Octave makes.

    A real factor multiplies the two parts of a complex one separately.  The
    eigenvalue search below has exact ties on real antisymmetric pages, which
    the last bit decides: the products must round alike.
    """

    left, right = narrowed(left), narrowed(right)
    if np.iscomplexobj(left) and np.iscomplexobj(right):
        return linalg.blas.zgemm(1.0, left, right)
    if not np.iscomplexobj(left) and not np.iscomplexobj(right):
        return linalg.blas.dgemm(1.0, left, right)
    if np.iscomplexobj(left):
        parts = _times(left.real, right), _times(left.imag, right)
    else:
        parts = _times(left, right.real), _times(left, right.imag)
    result = np.empty(parts[0].shape, dtype=complex)
    result.real, result.imag = parts
    return result


def _multiply(left, right):
    """``pagemtimes``: a single page is repeated along the other operand."""

    count = max(left.shape[2], right.shape[2])
    return np.stack([
        _times(left[:, :, min(page, left.shape[2] - 1)],
               right[:, :, min(page, right.shape[2] - 1)])
        for page in range(count)
    ], axis=2)


def _adjoint(values):
    return np.conj(np.swapaxes(values, 0, 1))


def _length(values):
    """Euclidean length down each page's column."""

    return np.sqrt(total(power(values), 0))


def _trimmed(values):
    """Give a single page back as a matrix."""

    return values[:, :, 0] if values.shape[2] == 1 else values


def _identity(size, count):
    return np.repeat(np.eye(size)[:, :, None], count, axis=2)


def _host(value):
    if hasattr(value, "__cuda_array_interface__"):
        raise NotImplementedError("GPU arrays are not ported")
    return pages(value)


# ------------------------------- tridiagonal -------------------------------
@np.errstate(all="ignore")
def pageTriDiagHouseholder(M):
    """Return ``T`` tridiagonal and ``Q`` with ``M = Q T Q'`` for every page.

    A sub-diagonal entry that is exactly zero divides zero by zero: a diagonal
    matrix comes out as NaN.
    """

    M = _host(M)
    size, columns, count = M.shape
    if size != columns:
        raise ValueError("Input matrix must be square")
    if np.fmax.reduce(modulus(M - _adjoint(M)), axis=None) < _SYMMETRY_TOLERANCE:
        symmetry = 1
    elif np.fmax.reduce(modulus(M + _adjoint(M)), axis=None) < _SYMMETRY_TOLERANCE:
        symmetry = -1
    else:
        raise ValueError(
            "Input matrix does not have any symmetry (symmetry and anti-symmetry "
            "for real matrices, or Hermitian and skew-Hermitian for complex "
            "matrices) to the working precision."
        )
    T, Q = M.copy(), np.eye(size)[:, :, None]
    for i in range(size - 2):
        v = T[i + 1:, i:i + 1].copy()
        first = v[:1].copy()
        # The sign avoids a loss of significance in the next difference.
        corner = quotient(product(-first, _length(v)), modulus(first))
        v[:1] = first - corner
        v = quotient(v, _length(v))
        P = np.eye(size - i - 1)[:, :, None] - 2 * _multiply(v, _adjoint(v))
        whole = _identity(size, count).astype(T.dtype)
        whole[i + 1:, i + 1:] = P
        Q = _multiply(Q, whole)
        T[i + 1:, i] = 0
        T[i, i + 1:] = 0
        T[i + 1, i] = corner[0, 0]
        T[i, i + 1] = symmetry * np.conj(corner[0, 0])
        T[i + 1:, i + 1:] = _multiply(
            _multiply(P, T[i + 1:, i + 1:]), _adjoint(P)
        )
    return _trimmed(T), _trimmed(Q)


# --------------------------------- eigenpairs ---------------------------------
def _shift(R):
    """Wilkinson's shift: the eigenvalue of the last 2x2 block nearest its corner."""

    a, b, c, d = R[-2, -2], R[-2, -1], R[-1, -2], R[-1, -1]
    mean = narrowed(quotient(a + d, 2.0))
    square = (
        product(mean, mean) if np.iscomplexobj(mean) else real_power(mean, 2)
    )
    root = np.emath.sqrt(narrowed(square - (product(a, d) - product(b, c))))
    choices = np.stack((mean + root, mean - root))
    nearest = np.argmin(modulus(choices - d), axis=0)
    return choices[nearest, np.arange(nearest.size)]


@np.errstate(all="ignore")
def pageTriDiagEig(T, Qtridiag):
    """Return ``V`` and ``e`` (one row per page) from tridiagonal pages.

    The last 2x2 rotation is applied twice to the first two columns of ``V``,
    as in the source: they are not eigenvectors any more.
    """

    T, Qtridiag = _host(T), _host(Qtridiag)
    size, count = T.shape[0], T.shape[2]
    if size < 2:
        raise IndexError("index (_,2): out of bound; value 2 out of bound 1")
    R, V = T, _identity(size, count)
    e = np.zeros((1, size, count), dtype=complex)
    turns = 0
    while size > 1:
        turns += 1
        if turns > _MOST_TURNS or not np.all(np.isfinite(R)):
            raise RuntimeError("the source would iterate endlessly on these pages")
        shift = _shift(R)
        diagonal = np.eye(size)[:, :, None]
        kept, R = _identity(size, count), R - shift * diagonal
        for i in range(size - 1):
            pair = R[i:i + 2, i:i + 1]
            c, s = quotient(pair, _length(pair))
            G = np.stack((
                np.concatenate((np.conj(c), np.conj(s))), np.concatenate((-s, c))
            ))
            kept = kept.astype(np.result_type(kept, G))
            kept[:, i:i + 2] = _multiply(kept[:, i:i + 2], _adjoint(G))
            R = R.astype(np.result_type(R, G))
            R[i:i + 2] = _multiply(G, R[i:i + 2])
        R = _multiply(R, kept) + shift * diagonal
        V = V.astype(np.result_type(V, kept))
        V[:, :size] = _multiply(V[:, :size], kept)
        corner = modulus(R[-1, -2]) / _DEFLATION_TOLERANCE
        if np.all(modulus(R[-1, -1]) > corner) and np.all(
            modulus(R[-2, -2]) > corner
        ):
            size -= 1
            e[0, size] = R[-1, -1]
            R = R[:size, :size]
    e[0, 0] = R[0, 0]
    V[:, :2] = _multiply(V[:, :2], kept)
    V = _multiply(Qtridiag, V)
    if not np.any(e.imag):
        e = e.real
    return _trimmed(V), _trimmed(e)


def _divide(left, right):
    """``left/right`` for square pages, through the transposed system."""

    result = np.empty(left.shape, dtype=complex)
    for page in range(left.shape[2]):
        factors, pivots, _ = linalg.lapack.zgetrf(right[:, :, page].T)
        result[:, :, page] = linalg.lapack.zgetrs(
            factors, pivots, left[:, :, page].T)[0].T
    return result


def pageexpm_skew_Hermitian(D):
    """Exponential of skew-Hermitian pages from the two functions above."""

    V, e = map(pages, pageTriDiagEig(*pageTriDiagHouseholder(_host(D))))
    return _trimmed(_divide(product(V, np.exp(e)), V))


# --------------------------------- Hessenberg ---------------------------------
def _norm(vector):
    """Octave's scaled Euclidean norm, component by component."""

    parts = np.stack((vector.real, vector.imag), axis=1).ravel() if (
        np.iscomplexobj(vector)) else vector
    scale, summed = 0.0, 1.0
    for value in np.abs(parts).tolist():
        if value == scale:
            summed += 1
        elif scale < value:
            ratio = scale / value
            summed = summed * (ratio * ratio) + 1
            scale = value
        elif value != 0:
            ratio = value / scale
            summed += ratio * ratio
    return scale * np.sqrt(summed)


def testHessHouseholder(A):
    """Return a Hessenberg matrix similar to ``A`` and the vector ``tau``.

    A Hermitian matrix of size three or more, or a first column already reduced
    to zero, stops as the source does: it uses a name before setting it.
    """

    A = matrix(A).copy()
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input matrix must be square")
    size = A.shape[0]
    if size < 2:
        raise IndexError("A(_,0): subscripts start at one")
    hermitian = np.array_equal(A, np.conj(A.T))
    tolerance = np.finfo(float).eps ** 2 * np.maximum(
        np.abs(A.real), np.abs(A.imag))
    tau = np.ones((size, 1), dtype=A.dtype)
    delta = None
    for r in range(1, size - 1):
        u = A[r:, r - 1].copy()
        V = _norm(u) ** 2
        corner = A[r, r - 1]
        if np.all(V > tolerance):
            if corner == 0:
                delta = V
                A[r, r - 1] = -np.sqrt(V)
                u[0] = np.sqrt(V)
                tau[r] = -A[r, r - 1]
            else:
                root = np.sqrt(modulus(corner) ** 2 * V)
                delta = V + root
                ratio = V / root
                tau[r] = -ratio * np.conj(corner)
                u[0] = (ratio + 1) * corner
                A[r, r - 1] = -V * corner / root
        if delta is None:
            raise UnboundLocalError("'delta' undefined")
        if hermitian:
            raise UnboundLocalError("'H' undefined")
        H = np.eye(size - r) - np.outer(u, np.conj(u / delta))
        A[:r, r:] = np.dot(A[:r, r:], H)
        A[r:, r:] = np.dot(np.dot(H, A[r:, r:]), H)
        A[r + 1:, r - 1] = 0
    tau[-1] = np.conj(A[-1, -2])
    return A, tau


__all__ = [
    "pageTriDiagEig",
    "pageTriDiagHouseholder",
    "pageexpm_skew_Hermitian",
    "testHessHouseholder",
]
