"""Literal ports of Cornell MMTools' block-diagonal random matrix generators.

GPL-v3 lineage.  Contract: docs/contracts/cornell-random-matrices.md.
Every normal draw comes from the ``randn`` callable given by the caller: it
receives a shape and returns an array.  No generator or seed is chosen here.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .matrix_exponentials import _narrow, pageexpm


def _host_only(use_gpu):
    if bool(np.asarray(use_gpu).item()):
        raise NotImplementedError(
            "Cornell's gpuArray random matrices are outside the CPU profile"
        )


def _count(value):
    return int(np.asarray(value).item())


def _sizes(n):
    return [int(size) for size in np.asarray(n).reshape(-1, order="F")]


def _block_draws(randn, sizes, count):
    """Draw every block, one after the other, on a block-diagonal array."""

    total = sum(sizes)
    result = np.zeros((total, total, count))
    start = 0
    for size in sizes:
        part = slice(start, start + size)
        result[part, part, :] = randn((size, size, count))
        start += size
    return result


def _upper_indices(sizes):
    """Rows and columns above the diagonal of each block, column by column."""

    rows, columns, start = [], [], 0
    for size in sizes:
        for column in range(1, size):
            rows.extend(start + row for row in range(column))
            columns.extend([start + column] * column)
        start += size
    return np.asarray(rows, dtype=np.intp), np.asarray(columns, dtype=np.intp)


def _hermitian_like(n, n3, randn, sign, unit):
    """Fill the upper part, mirror it with ``sign``, then draw the diagonal."""

    sizes, count = _sizes(n), _count(n3)
    if all(size == 1 for size in sizes):
        return unit * _block_draws(randn, sizes, count)
    total = sum(sizes)
    rows, columns = _upper_indices(sizes)
    shape = (1, rows.size * count)
    real = randn(shape)
    values = (real + 1j * randn(shape)) / np.sqrt(2)
    result = np.zeros((total, total, count), dtype=complex)
    result[rows, columns, :] = values.reshape((rows.size, count), order="F")
    result = result + sign * np.conj(np.transpose(result, (1, 0, 2)))
    index = np.arange(total)
    diagonal = randn((1, total * count))
    result[index, index, :] = unit * diagonal.reshape((total, count), order="F")
    return _narrow(result)


def random_special_matrix_generator(use_gpu=False, *, randn):
    """Return Cornell's hermitian and skew-hermitian generators."""

    _host_only(use_gpu)
    return {
        "hermitian": lambda n, n3: _hermitian_like(n, n3, randn, 1, 1.0),
        "skew_hermitian": lambda n, n3: _hermitian_like(n, n3, randn, -1, 1j),
    }


def _phase_fixed_qr(Z, size, count, randn):
    """Orthogonalise Z and move the phases of R into Q; draw again if singular."""

    # Pages, present only in the retry below, are laid side by side as Octave does.
    Q, R = np.linalg.qr(Z.reshape((size, -1), order="F"), mode="complete")
    diagonal = np.diag(R)
    with np.errstate(all="ignore"):
        phase = diagonal / np.abs(diagonal)
    if np.any(np.isnan(phase)):
        real = randn((size, size, count))
        Z = (real + 1j * randn((size, size, count))) / np.sqrt(2)
        return _phase_fixed_qr(Z, size, count, randn)
    return Q * phase


def _haar(n, n3, randn):
    array = np.asarray(n)
    if array.ndim > 1 and array.shape[0] > 1:
        raise ValueError("arrayfun: dimensions mismatch")
    sizes, count = _sizes(n), _count(n3)
    real = _block_draws(randn, sizes, count)
    Z = (real + 1j * _block_draws(randn, sizes, count)) / np.sqrt(2)
    result = np.zeros(Z.shape, dtype=complex)
    start = 0
    for size in sizes:
        part = slice(start, start + size)
        for page in range(count):
            result[part, part, page] = _phase_fixed_qr(
                Z[part, part, page], size, count, randn
            )
        start += size
    return _narrow(result)


def _near_identity_exponential(n, n3, eps, randn):
    count = _count(n3)
    exponent = _narrow(eps * _hermitian_like(n, n3, randn, -1, 1j))  # real when eps is 0
    if count >= 3:
        return pageexpm(exponent)[0]
    return _narrow(
        np.stack([expm(exponent[:, :, page]) for page in range(count)], axis=2)
    )


def _near_identity_root(n, n3, rootn, randn):
    matrices = _haar(n, n3, randn)
    result = np.empty(matrices.shape, dtype=complex)
    for page in range(matrices.shape[2]):
        values, vectors = np.linalg.eig(matrices[:, :, page])
        powered = vectors * np.power(values.astype(complex), 1 / rootn)
        result[:, :, page] = np.linalg.solve(vectors.T, powered.T).T
    return _narrow(result)


def random_unitary_matrix_generator(use_gpu=False, *, randn):
    """Return Cornell's Haar and close-to-identity unitary generators."""

    _host_only(use_gpu)
    return {
        "haar": lambda n, n3: _haar(n, n3, randn),
        "identity_exp": lambda n, n3, eps: _near_identity_exponential(
            n, n3, eps, randn
        ),
        "identity_rootn": lambda n, n3, rootn: _near_identity_root(
            n, n3, rootn, randn
        ),
    }


def blkdiag_rand(use_gpu, *, randn):
    """Gather the five generators and the GPU flag, in the source's order."""

    return {
        **random_unitary_matrix_generator(use_gpu, randn=randn),
        **random_special_matrix_generator(use_gpu, randn=randn),
        "gpu_yes": use_gpu,
    }


__all__ = [
    "blkdiag_rand",
    "random_special_matrix_generator",
    "random_unitary_matrix_generator",
]
