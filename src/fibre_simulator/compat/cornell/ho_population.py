"""Literal NumPy port of Cornell's holmium population equations."""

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


def _inputs(N, N_total, A, Gamma, kijkl, R, level_count):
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
        _real_if_possible(np.take(populations, [index], axis=0)) for index in range(level_count)
    )
    couplings = tuple(coupling[index] for index in range(4))
    channels = tuple(_channel(rates, index) for index in range(6))
    return N0, levels, transitions, decay, couplings, channels


@np.errstate(invalid="ignore", over="ignore")
def F(N, N_total, A, Gamma, kijkl, R):
    N0, (N1, N2, N3, N4), A, Gamma, k, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, 4
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    k2101, k1012, k3101, k1013 = k
    wa04, wa03, wa02, wa01, wa14, we10 = rates
    dN1 = (
        _sub(_add(_sub(_add(_sub(_add(_sub(_sub(_add(_add(_add(_mul(A[2, 1], N2), _mul(A[3, 1], N3)), _mul(A[4, 1], N4)),
          _mul(Gamma[1], N2)), _mul(_add(A[1, 0], Gamma[0]), N1)),
          _mul(we10, N1)), _mul(wa01, N0)), _mul(wa14, N1)),
          _mul(_mul(_mul(2, k2101), N2), N0)), _mul(_mul(2, k1012), _square(N1))),
          _mul(_mul(_mul(2, k3101), N3), N0)), _mul(_mul(2, k1013), _square(N1)))
    )
    dN2 = (
        _add(_sub(_add(_sub(_add(_add(_mul(A[3, 2], N3), _mul(A[4, 2], N4)), _mul(Gamma[2], N3)),
          _mul(_add(_add(A[2, 0], A[2, 1]), Gamma[1]), N2)),
          _mul(wa02, N0)), _mul(_mul(k2101, N2), N0)), _mul(k1012, _square(N1)))
    )
    dN3 = (
        _add(_sub(_add(_sub(_add(_mul(A[4, 3], N4), _mul(Gamma[3], N4)),
          _mul(_add(_add(_add(A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), N3)),
          _mul(wa03, N0)), _mul(_mul(k3101, N3), N0)), _mul(k1013, _square(N1)))
    )
    dN4 = (
        _add(_add(_mul(-(_add(_add(_add(_add(A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3])), N4),
          _mul(wa04, N0)), _mul(wa14, N1))
    )
    return _real_if_possible(
        np.concatenate((dN1, dN2, dN3, dN4), axis=0)
    ).copy()


@np.errstate(invalid="ignore", over="ignore")
def J(N, N_total, A, Gamma, kijkl, R):
    N0, (N1, N2, N3), A, Gamma, k, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, 3
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    k2101, k1012, k3101, k1013 = k
    wa04, wa03, wa02, wa01, wa14, we10 = rates
    row1 = (
        _sub(_sub(_sub(_sub(_sub(_sub(_sub(_sub(-A[1, 0], Gamma[0]), wa01), wa14), we10),
          _mul(_mul(4, N1), k1012)), _mul(_mul(4, N1), k1013)),
          _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
        _sub(_add(_sub(_add(A[2, 1], Gamma[1]), wa01),
          _mul(_mul(2, k2101), _sub(N0, N2))), _mul(_mul(2, N3), k3101)),
        _sub(_add(_sub(A[3, 1], wa01), _mul(_mul(2, k3101), _sub(N0, N3))), _mul(_mul(2, N2), k2101)),
        _sub(_sub(_sub(A[4, 1], wa01), _mul(_mul(2, N2), k2101)), _mul(_mul(2, N3), k3101)),
    )
    row2 = (
        _add(_sub(_mul(_mul(2, N1), k1012), wa02), _mul(N2, k2101)),
        _add(_sub(_sub(_sub(-A[2, 1], Gamma[1]), wa02), A[2, 0]),
          _mul(_sub(N2, N0), k2101)),
        _add(_sub(_add(A[3, 2], Gamma[2]), wa02), _mul(N2, k2101)),
        _add(_sub(A[4, 2], wa02), _mul(N2, k2101)),
    )
    row3 = (
        _add(_sub(_mul(_mul(2, N1), k1013), wa03), _mul(N3, k3101)),
        _sub(_mul(N3, k3101), wa03),
        _add(_sub(_sub(_sub(_sub(-A[3, 1], A[3, 2]), Gamma[2]), wa03), A[3, 0]),
          _mul(_sub(N3, N0), k3101)),
        _add(_sub(_add(A[4, 3], Gamma[3]), wa03), _mul(N3, k3101)),
    )
    row4 = (
        _sub(wa14, wa04),
        -wa04,
        -wa04,
        _sub(_sub(_sub(_sub(_sub(-A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), wa04),
    )
    rows = tuple(np.concatenate(row, axis=1) for row in (row1, row2, row3, row4))
    return _real_if_possible(np.concatenate(rows, axis=0)).copy()


def FJ_Ho():
    """Return Cornell's ordered holmium equation/Jacobian container."""

    return {"F": F, "J": J}


__all__ = ["FJ_Ho"]
