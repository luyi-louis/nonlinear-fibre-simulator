"""Literal NumPy adaptation of Cornell FJ_Tm, with its selective repmat kept as it is."""

from __future__ import annotations

import numpy as np

from ._population_arithmetic import (
    _native_sum, _real_if_possible, _select_operators, _square, _subtract,
)


def _channel(values, index):
    channel = np.take(values, index, axis=9)
    while channel.ndim > 8 and channel.shape[-1] == 1:
        channel = np.squeeze(channel, axis=-1)
    return channel


def _inputs(N, N_total, A, Gamma, kijkl, R, level_indices):
    populations = np.asarray(N)
    total = np.asarray(N_total)
    total = total.reshape(total.shape + (1,) * max(0, populations.ndim - total.ndim))
    N0 = _real_if_possible(_subtract(total, _native_sum(populations)))
    levels = tuple(_real_if_possible(np.take(populations, [index], axis=0)) for index in level_indices)
    coupling = np.asarray(kijkl).reshape(-1, order="F")
    # Source reads every coupling before its first photon-channel access.
    couplings = tuple(coupling[index] for index in range(8))
    rates = np.asarray(R)
    channels = tuple(_channel(rates, index) for index in range(14))
    return (N0, levels, np.asarray(A), np.asarray(Gamma).reshape(-1, order="F"),
            couplings, channels, populations, rates)


def _cat(values, axis):
    # Octave cat retains single if one argument is single, including its
    # literal double zeros. NumPy's usual double promotion would differ.
    arrays = tuple(np.asarray(value) for value in values)
    result = np.concatenate(arrays, axis=axis)
    if any(value.dtype in (np.float32, np.complex64) for value in arrays):
        dtype = np.complex64 if any(np.iscomplexobj(value) for value in arrays) else np.float32
        result = result.astype(dtype, copy=False)
    return _real_if_possible(result)


# Octave evaluates the measured Inf/NaN population cases silently. Keep the
# same values while restoring the caller's NumPy policy after every call.
@np.errstate(invalid="ignore", over="ignore")
def F(N, N_total, A, Gamma, kijkl, R):
    N0, levels, A, Gamma, k, channels, populations, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, range(7)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    N1, N2, N3, N4, N5, N6, N7 = levels
    k3101, k1310, k2101, k1012, k5203, k5631, k5751, k5313 = k
    wa05, wa04, wa03, wa02, wa01, wa14, wa35, wa13, wa23, we50, we30, we31, we10, we32 = channels
    dN1 = (
        _sub(_add(_add(_sub(_add(_sub(_add(_sub(_add(_add(_sub(_sub(_add(_add(_add(_add(_add(_add(_mul(A[2, 1], N2), _mul(A[3, 1], N3)), _mul(A[4, 1], N4)),
          _mul(A[5, 1], N5)), _mul(A[6, 1], N6)), _mul(A[7, 1], N7)),
          _mul(Gamma[1], N2)), _mul(_add(A[1, 0], Gamma[0]), N1)),
          _mul(we10, N1)), _mul(we31, N3)), _mul(wa01, N0)), _mul(_add(wa13, wa14), N1)),
          _mul(_mul(_mul(2, k3101), N3), N0)), _mul(_mul(2, k1310), _square(N1))),
          _mul(_mul(_mul(2, k2101), N2), N0)), _mul(_mul(2, k1012), _square(N1))),
          _mul(_mul(k5631, N5), N3)), _mul(k5751, _square(N5))), _mul(_mul(k5313, N5), N1))
    )
    dN2 = (
        _add(_add(_sub(_sub(_add(_add(_sub(_add(_add(_add(_add(_add(_mul(A[3, 2], N3), _mul(A[4, 2], N4)), _mul(A[5, 2], N5)),
          _mul(A[6, 2], N6)), _mul(A[7, 2], N7)), _mul(Gamma[2], N3)),
          _mul(_add(_add(A[2, 0], A[2, 1]), Gamma[1]), N2)),
          _mul(we32, N3)), _mul(wa02, N0)), _mul(wa23, N2)),
          _mul(_mul(k2101, N2), N0)), _mul(k1012, _square(N1))), _mul(_mul(k5203, N5), N0))
    )
    dN3 = (
        _add(_add(_sub(_add(_sub(_sub(_add(_add(_add(_sub(_sub(_add(_add(_add(_add(_mul(A[4, 3], N4), _mul(A[5, 3], N5)), _mul(A[6, 3], N6)),
          _mul(A[7, 3], N7)), _mul(Gamma[3], N4)),
          _mul(_add(_add(_add(A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), N3)),
          _mul(_add(_add(we30, we31), we32), N3)), _mul(wa03, N0)), _mul(wa13, N1)),
          _mul(wa23, N2)), _mul(wa35, N3)), _mul(_mul(k3101, N3), N0)),
          _mul(k1310, _square(N1))), _mul(_mul(k5631, N5), N3)), _mul(_mul(k5313, N5), N1)),
          _mul(_mul(k5203, N5), N0))
    )
    dN4 = (
        _add(_add(_add(_sub(_add(_add(_add(_mul(A[5, 4], N5), _mul(A[6, 4], N6)), _mul(A[7, 4], N7)), _mul(Gamma[4], N5)),
          _mul(_add(_add(_add(_add(A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), N4)),
          _mul(wa04, N0)), _mul(wa14, N1)), _mul(_mul(k5313, N5), N1))
    )
    dN5 = (
        _sub(_sub(_sub(_sub(_add(_add(_sub(_sub(_add(_add(_mul(A[6, 5], N6), _mul(A[7, 5], N7)), _mul(Gamma[5], N6)),
          _mul(_add(_add(_add(_add(_add(A[5, 0], A[5, 1]), A[5, 2]), A[5, 3]), A[5, 4]), Gamma[4]), N5)),
          _mul(we50, N5)), _mul(wa05, N0)), _mul(wa35, N3)), _mul(_mul(k5631, N5), N3)),
          _mul(_mul(2, k5751), _square(N5))), _mul(_mul(k5313, N5), N1)), _mul(_mul(k5203, N5), N0))
    )
    dN6 = (
        _add(_sub(_add(_mul(A[7, 6], N7), _mul(Gamma[6], N7)),
          _mul(_add(_add(_add(_add(_add(_add(A[6, 0], A[6, 1]), A[6, 2]), A[6, 3]), A[6, 4]),
             A[6, 5]), Gamma[5]), N6)),
          _mul(_mul(k5631, N5), N3))
    )
    dN7 = (
        _add(_mul(-(_add(_add(_add(_add(_add(_add(_add(A[7, 0], A[7, 1]), A[7, 2]), A[7, 3]), A[7, 4]),
            A[7, 5]), A[7, 6]), Gamma[6])), N7),
          _mul(k5751, _square(N5)))
    )
    if populations.shape[7] != rates.shape[7]:
        repeats = (1, 1, 1, 1, 1, 1, 1, rates.shape[7])
        dN6 = np.tile(dN6, repeats)
        dN7 = np.tile(dN7, repeats)
    return _cat((dN1, dN2, dN3, dN4, dN5, dN6, dN7), axis=0)


@np.errstate(invalid="ignore", over="ignore")
def J(N, N_total, A, Gamma, kijkl, R):
    N0, (N1, N2, N3, N5), A, Gamma, k, channels, populations, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, (0, 1, 2, 4)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    k3101, k1310, k2101, k1012, k5203, k5631, k5751, k5313 = k
    wa05, wa04, wa03, wa02, wa01, wa14, wa35, wa13, wa23, we50, we30, we31, we10, we32 = channels
    row1 = (
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[1, 0], Gamma[0]), wa01), wa13), wa14), we10),
          _mul(_mul(4, N1), k1012)), _mul(_mul(4, N1), k1310)), _mul(_mul(2, N2), k2101)),
          _mul(_mul(2, N3), k3101)), _mul(N5, k5313)),
        _add(_sub(_sub(_add(A[2, 1], Gamma[1]), wa01), _mul(_mul(2, N3), k3101)), _mul(_mul(2, k2101), _sub(N0, N2))),
        _add(_add(_sub(_add(_sub(A[3, 1], wa01), we31), _mul(_mul(2, N2), k2101)), _mul(N5, k5631)), _mul(_mul(2, k3101), _sub(N0, N3))),
        _sub(_sub(_sub(A[4, 1], wa01), _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
        _add(_add(_sub(_sub(_sub(_sub(A[5, 1], wa01), _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
          _mul(N1, k5313)), _mul(N3, k5631)), _mul(_mul(2, N5), k5751)),
        _sub(_sub(_sub(A[6, 1], wa01), _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
        _sub(_sub(_sub(A[7, 1], wa01), _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
    )
    row2 = (
        _sub(_add(_sub(_mul(_mul(2, N1), k1012), wa02), _mul(N2, k2101)), _mul(N5, k5203)),
        _sub(_sub(_sub(_sub(_sub(_sub(_mul(_sub(N2, N0), k2101), A[2, 1]), Gamma[1]), wa02), wa23), A[2, 0]), _mul(N5, k5203)),
        _sub(_add(_add(_sub(_add(A[3, 2], Gamma[2]), wa02), we32), _mul(N2, k2101)), _mul(N5, k5203)),
        _sub(_add(_sub(A[4, 2], wa02), _mul(N2, k2101)), _mul(N5, k5203)),
        _add(_add(_sub(A[5, 2], wa02), _mul(N2, k2101)), _mul(k5203, _sub(N0, N5))),
        _sub(_add(_sub(A[6, 2], wa02), _mul(N2, k2101)), _mul(N5, k5203)),
        _sub(_add(_sub(A[7, 2], wa02), _mul(N2, k2101)), _mul(N5, k5203)),
    )
    row3 = (
        _add(_sub(_add(_add(_sub(wa13, wa03), _mul(_mul(2, N1), k1310)), _mul(N3, k3101)), _mul(N5, k5203)), _mul(N5, k5313)),
        _sub(_add(_sub(wa23, wa03), _mul(N3, k3101)), _mul(N5, k5203)),
        _sub(_sub(_add(_sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[3, 1], A[3, 2]), Gamma[2]), wa03), wa35), we30), we31),
          we32), A[3, 0]), _mul(_sub(N3, N0), k3101)), _mul(N5, k5203)), _mul(N5, k5631)),
        _sub(_add(_sub(_add(A[4, 3], Gamma[3]), wa03), _mul(N3, k3101)), _mul(N5, k5203)),
        _add(_sub(_add(_add(_sub(A[5, 3], wa03), _mul(N3, k3101)), _mul(N1, k5313)), _mul(N3, k5631)), _mul(k5203, _sub(N0, N5))),
        _sub(_add(_sub(A[6, 3], wa03), _mul(N3, k3101)), _mul(N5, k5203)),
        _sub(_add(_sub(A[7, 3], wa03), _mul(N3, k3101)), _mul(N5, k5203)),
    )
    row4 = (
        _add(_sub(wa14, wa04), _mul(N5, k5313)), -wa04, -wa04,
        _sub(_sub(_sub(_sub(_sub(-A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), wa04),
        _add(_sub(_add(A[5, 4], Gamma[4]), wa04), _mul(N1, k5313)),
        _sub(A[6, 4], wa04), _sub(A[7, 4], wa04),
    )
    row5 = (
        _sub(_sub(_mul(N5, k5203), wa05), _mul(N5, k5313)),
        _sub(_mul(N5, k5203), wa05),
        _sub(_add(_sub(wa35, wa05), _mul(N5, k5203)), _mul(N5, k5631)),
        _sub(_mul(N5, k5203), wa05),
        _sub(_sub(_sub(_add(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[5, 1], A[5, 2]), A[5, 3]), A[5, 4]), Gamma[4]), wa05),
          we50), A[5, 0]), _mul(_sub(N5, N0), k5203)), _mul(N1, k5313)),
          _mul(N3, k5631)), _mul(_mul(4, N5), k5751)),
        _add(_sub(_add(A[6, 5], Gamma[5]), wa05), _mul(N5, k5203)),
        _add(_sub(A[7, 5], wa05), _mul(N5, k5203)),
    )
    d63 = _mul(N5, k5631)
    d65 = _mul(N3, k5631)
    d66 = _sub(_sub(_sub(_sub(_sub(_sub(-A[6, 0], A[6, 1]), A[6, 2]), A[6, 3]), A[6, 4]), A[6, 5]), Gamma[5])
    d67 = _add(A[7, 6], Gamma[6])
    d75 = _mul(_mul(2, N5), k5751)
    d77 = _sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[7, 0], A[7, 1]), A[7, 2]), A[7, 3]), A[7, 4]), A[7, 5]), A[7, 6]), Gamma[6])
    nx, ny, count = rates.shape[2], rates.shape[3], rates.shape[7]
    if populations.shape[7] != count:
        repeats = (1, 1, 1, 1, 1, 1, 1, count)
        d63 = np.tile(d63, repeats)
        d65 = np.tile(d65, repeats)
        d75 = np.tile(d75, repeats)
    constant_shape = (1, 1, nx, ny, 1, 1, 1, count)
    zeros = np.zeros(constant_shape)
    d66 = np.tile(np.asarray(d66).reshape((1,) * 8), constant_shape)
    d67 = np.tile(np.asarray(d67).reshape((1,) * 8), constant_shape)
    d77 = np.tile(np.asarray(d77).reshape((1,) * 8), constant_shape)
    row6 = (zeros, zeros, d63, zeros, d65, d66, d67)
    row7 = (zeros, zeros, zeros, zeros, d75, zeros, d77)
    rows = (row1, row2, row3, row4, row5, row6, row7)
    return _cat(tuple(_cat(row, axis=1) for row in rows), axis=0)


def FJ_Tm():
    """Return Cornell's ordered thulium population/Jacobian container."""
    return {"F": F, "J": J}


__all__ = ["FJ_Tm"]
