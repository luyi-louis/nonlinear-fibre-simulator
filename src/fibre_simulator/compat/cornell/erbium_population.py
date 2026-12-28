"""Literal NumPy port of Cornell's erbium population equations."""

from __future__ import annotations

import numpy as np

from ._population_arithmetic import (
    _native_sum, _real_if_possible, _select_operators, _square, _subtract,
)


def _channel(values, index):
    channel = np.take(np.asarray(values), index, axis=9)
    while channel.ndim > 8 and channel.shape[-1] == 1:
        channel = np.squeeze(channel, axis=-1)
    return channel


def _inputs(N, N_total, A, Gamma, kijkl, R, level_indices):
    populations = np.asarray(N)
    total = np.asarray(N_total)
    transitions = np.asarray(A)
    decay = np.asarray(Gamma).reshape(-1, order="F")
    coupling = np.asarray(kijkl).reshape(-1, order="F")
    rates = np.asarray(R)
    total = total.reshape(
        total.shape + (1,) * max(0, populations.ndim - total.ndim)
    )
    N0 = _real_if_possible(_subtract(total, _native_sum(populations)))
    levels = tuple(
        _real_if_possible(np.take(populations, [index], axis=0)) for index in level_indices
    )
    coupling = tuple(coupling[index] for index in range(4))
    channels = tuple(_channel(rates, index) for index in range(15))
    return N0, levels, transitions, decay, coupling, channels


@np.errstate(invalid="ignore", over="ignore")
def F(N, N_total, A, Gamma, kijkl, R):
    N0, levels, A, Gamma, k, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, range(8)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    N1, N2, N3, N4, N5, N6, N7, N8 = levels
    k1103, k2206, k5031, k4251 = k[:4]
    (
        wa08, wa07, wa06, wa05, wa04, wa03, wa02, wa01,
        wa15, wa26, wa12, wa23, we10, we21, we32,
    ) = rates
    dN1 = (
        _add(_add(_sub(_sub(_add(_add(_sub(_sub(_add(_add(_add(_add(_add(_add(_add(_mul(A[2, 1], N2), _mul(A[3, 1], N3)), _mul(A[4, 1], N4)),
          _mul(A[5, 1], N5)), _mul(A[6, 1], N6)), _mul(A[7, 1], N7)), _mul(A[8, 1], N8)),
          _mul(Gamma[1], N2)), _mul(_add(A[1, 0], Gamma[0]), N1)),
          _mul(we10, N1)), _mul(we21, N2)), _mul(wa01, N0)), _mul(_add(wa12, wa15), N1)),
          _mul(_mul(2, k1103), _square(N1))), _mul(_mul(k4251, N2), N4)), _mul(_mul(k5031, N0), N5))
    )
    dN2 = (
        _sub(_sub(_sub(_sub(_add(_add(_sub(_add(_sub(_add(_add(_add(_add(_add(_add(_mul(A[3, 2], N3), _mul(A[4, 2], N4)), _mul(A[5, 2], N5)),
          _mul(A[6, 2], N6)), _mul(A[7, 2], N7)), _mul(A[8, 2], N8)),
          _mul(Gamma[2], N3)), _mul(_add(_add(A[2, 0], A[2, 1]), Gamma[1]), N2)),
          _mul(we32, N3)), _mul(we21, N2)), _mul(wa02, N0)), _mul(wa12, N1)),
          _mul(wa23, N2)), _mul(wa26, N2)), _mul(_mul(2, k2206), _square(N2))), _mul(_mul(k4251, N2), N4))
    )
    dN3 = (
        _add(_add(_add(_add(_sub(_sub(_add(_add(_add(_add(_add(_mul(A[4, 3], N4), _mul(A[5, 3], N5)), _mul(A[6, 3], N6)),
          _mul(A[7, 3], N7)), _mul(A[8, 3], N8)), _mul(Gamma[3], N4)),
          _mul(_add(_add(_add(A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), N3)),
          _mul(we32, N3)), _mul(wa03, N0)), _mul(wa23, N2)),
          _mul(k1103, _square(N1))), _mul(_mul(k5031, N0), N5))
    )
    dN4 = (
        _sub(_add(_sub(_add(_add(_add(_add(_mul(A[5, 4], N5), _mul(A[6, 4], N6)), _mul(A[7, 4], N7)), _mul(A[8, 4], N8)),
          _mul(Gamma[4], N5)),
          _mul(_add(_add(_add(_add(A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), N4)),
          _mul(wa04, N0)), _mul(_mul(k4251, N2), N4))
    )
    dN5 = (
        _sub(_add(_add(_add(_sub(_add(_add(_add(_mul(A[6, 5], N6), _mul(A[7, 5], N7)), _mul(A[8, 5], N8)), _mul(Gamma[5], N6)),
          _mul(_add(_add(_add(_add(_add(A[5, 0], A[5, 1]), A[5, 2]), A[5, 3]), A[5, 4]),
             Gamma[4]), N5)),
          _mul(wa05, N0)), _mul(wa15, N1)), _mul(_mul(k4251, N2), N4)), _mul(_mul(k5031, N0), N5))
    )
    dN6 = (
        _add(_add(_add(_sub(_add(_add(_mul(A[7, 6], N7), _mul(A[8, 6], N8)), _mul(Gamma[6], N7)),
          _mul(_add(_add(_add(_add(_add(_add(A[6, 0], A[6, 1]), A[6, 2]), A[6, 3]), A[6, 4]),
             A[6, 5]), Gamma[5]), N6)),
          _mul(wa06, N0)), _mul(wa26, N2)), _mul(k2206, _square(N2)))
    )
    dN7 = (
        _add(_sub(_add(_mul(A[8, 7], N8), _mul(Gamma[7], N8)),
          _mul(_add(_add(_add(_add(_add(_add(_add(A[7, 0], A[7, 1]), A[7, 2]), A[7, 3]), A[7, 4]),
             A[7, 5]), A[7, 6]), Gamma[6]), N7)),
          _mul(wa07, N0))
    )
    dN8 = (
        _add(_mul(-(_add(_add(_add(_add(_add(_add(_add(_add(A[8, 0], A[8, 1]), A[8, 2]), A[8, 3]), A[8, 4]),
            A[8, 5]), A[8, 6]), A[8, 7]), Gamma[7])), N8),
          _mul(wa08, N0))
    )
    return _real_if_possible(np.concatenate(
        (dN1, dN2, dN3, dN4, dN5, dN6, dN7, dN8), axis=0
    )).copy()


@np.errstate(invalid="ignore", over="ignore")
def J(N, N_total, A, Gamma, kijkl, R):
    N0, (N1, N2, N4, N5), A, Gamma, k, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, (0, 1, 3, 4)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    k1103, k2206, k5031, k4251 = k[:4]
    (
        wa08, wa07, wa06, wa05, wa04, wa03, wa02, wa01,
        wa15, wa26, wa12, wa23, we10, we21, we32,
    ) = rates
    row1 = (
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[1, 0], Gamma[0]), wa01), wa12), wa15), we10),
          _mul(_mul(4, N1), k1103)), _mul(N5, k5031)),
        _sub(_add(_add(_sub(_add(A[2, 1], Gamma[1]), wa01), we21), _mul(N4, k4251)), _mul(N5, k5031)),
        _sub(_sub(A[3, 1], wa01), _mul(N5, k5031)),
        _sub(_add(_sub(A[4, 1], wa01), _mul(N2, k4251)), _mul(N5, k5031)),
        _add(_sub(A[5, 1], wa01), _mul(_sub(N0, N5), k5031)),
        _sub(_sub(A[6, 1], wa01), _mul(N5, k5031)),
        _sub(_sub(A[7, 1], wa01), _mul(N5, k5031)),
        _sub(_sub(A[8, 1], wa01), _mul(N5, k5031)),
    )
    row2 = (
        _sub(wa12, wa02),
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[2, 0], A[2, 1]), Gamma[1]), wa02), wa23), wa26), we21),
          _mul(_mul(4, N2), k2206)), _mul(N4, k4251)),
        _add(_sub(_add(A[3, 2], Gamma[2]), wa02), we32),
        _sub(_sub(A[4, 2], wa02), _mul(N2, k4251)),
        _sub(A[5, 2], wa02),
        _sub(A[6, 2], wa02),
        _sub(A[7, 2], wa02),
        _sub(A[8, 2], wa02),
    )
    row3 = (
        _sub(_sub(_mul(_mul(2, N1), k1103), wa03), _mul(N5, k5031)),
        _sub(_sub(wa23, wa03), _mul(N5, k5031)),
        _sub(_sub(_sub(_sub(_sub(_sub(-A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), wa03), we32),
          _mul(N5, k5031)),
        _sub(_sub(_add(A[4, 3], Gamma[3]), wa03), _mul(N5, k5031)),
        _add(_sub(A[5, 3], wa03), _mul(_sub(N0, N5), k5031)),
        _sub(_sub(A[6, 3], wa03), _mul(N5, k5031)),
        _sub(_sub(A[7, 3], wa03), _mul(N5, k5031)),
        _sub(_sub(A[8, 3], wa03), _mul(N5, k5031)),
    )
    row4 = (
        -wa04,
        _sub(-wa04, _mul(N4, k4251)),
        -wa04,
        _sub(_sub(_sub(_sub(_sub(_sub(-A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), wa04),
          _mul(N2, k4251)),
        _sub(_add(A[5, 4], Gamma[4]), wa04),
        _sub(A[6, 4], wa04),
        _sub(A[7, 4], wa04),
        _sub(A[8, 4], wa04),
    )
    row5 = (
        _add(_sub(wa15, wa05), _mul(N5, k5031)),
        _add(_sub(_mul(N4, k4251), wa05), _mul(N5, k5031)),
        _sub(_mul(N5, k5031), wa05),
        _add(_sub(_mul(N2, k4251), wa05), _mul(N5, k5031)),
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_mul(_sub(N5, N0), k5031), A[5, 1]), A[5, 2]), A[5, 3]),
          A[5, 4]), Gamma[4]), wa05), A[5, 0]),
        _add(_sub(_add(A[6, 5], Gamma[5]), wa05), _mul(N5, k5031)),
        _add(_sub(A[7, 5], wa05), _mul(N5, k5031)),
        _add(_sub(A[8, 5], wa05), _mul(N5, k5031)),
    )
    row6 = (
        -wa06,
        _add(_sub(wa26, wa06), _mul(_mul(2, N2), k2206)),
        -wa06,
        -wa06,
        -wa06,
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[6, 0], A[6, 1]), A[6, 2]), A[6, 3]), A[6, 4]),
          A[6, 5]), Gamma[5]), wa06),
        _sub(_add(A[7, 6], Gamma[6]), wa06),
        _sub(A[8, 6], wa06),
    )
    row7 = (
        -wa07,
        -wa07,
        -wa07,
        -wa07,
        -wa07,
        -wa07,
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[7, 0], A[7, 1]), A[7, 2]), A[7, 3]), A[7, 4]),
          A[7, 5]), A[7, 6]), Gamma[6]), wa07),
        _sub(_add(A[8, 7], Gamma[7]), wa07),
    )
    row8 = (
        -wa08,
        -wa08,
        -wa08,
        -wa08,
        -wa08,
        -wa08,
        -wa08,
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[8, 0], A[8, 1]), A[8, 2]), A[8, 3]), A[8, 4]),
          A[8, 5]), A[8, 6]), A[8, 7]), Gamma[7]), wa08),
    )
    rows = tuple(
        np.concatenate(row, axis=1)
        for row in (row1, row2, row3, row4, row5, row6, row7, row8)
    )
    return _real_if_possible(np.concatenate(rows, axis=0)).copy()


def FJ_Er():
    """Return Cornell's ordered erbium equation/Jacobian container."""

    return {"F": F, "J": J}


__all__ = ["FJ_Er"]
