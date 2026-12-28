"""Literal NumPy adaptation of Cornell FJ_Nd, with its replication kept as it is."""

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
    levels = tuple(
        _real_if_possible(np.take(populations, [index], axis=0)) for index in level_indices
    )
    coupling = np.asarray(kijkl).reshape(-1, order="F")
    # Source reads every coupling before its first photon-channel access.
    couplings = tuple(coupling[index] for index in range(5))
    rates = np.asarray(R)
    channels = tuple(_channel(rates, index) for index in range(13))
    return (N0, levels, np.asarray(A), np.asarray(Gamma).reshape(-1, order="F"),
            couplings, channels, rates)


def _repeat(shape, *cells):
    return tuple(np.tile(np.asarray(cell).reshape((1,) * 8), shape) for cell in cells)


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
    N0, levels, A, Gamma, couplings, channels, _ = _inputs(
        N, N_total, A, Gamma, kijkl, R, range(11)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    N1, N2, N3, N4, N5, N6, N7, N8, N9, N10, N11 = levels
    k4438, k4429, k440110, k440011, k4033 = couplings
    (wa0011, wa0010, wa09, wa08, wa07, wa06, wa05, wa04, wa03,
     wa49, we40, we41, we42) = channels

    dN1 = _mul(A[2, 1], N2)
    dN1 = _add(dN1, _mul(A[3, 1], N3))
    dN1 = _add(dN1, _mul(A[4, 1], N4))
    dN1 = _add(dN1, _mul(A[5, 1], N5))
    dN1 = _add(dN1, _mul(A[6, 1], N6))
    dN1 = _add(dN1, _mul(A[7, 1], N7))
    dN1 = _add(dN1, _mul(A[8, 1], N8))
    dN1 = _add(dN1, _mul(A[9, 1], N9))
    dN1 = _add(dN1, _mul(A[10, 1], N10))
    dN1 = _add(dN1, _mul(A[11, 1], N11))
    dN1 = _add(dN1, _mul(Gamma[1], N2))
    dN1 = _sub(dN1, _mul(_add(A[1, 0], Gamma[0]), N1))
    dN1 = _add(dN1, _mul(we41, N4))
    dN1 = _add(dN1, _mul(k440110, _square(N4)))

    dN2 = _mul(A[3, 2], N3)
    dN2 = _add(dN2, _mul(A[4, 2], N4))
    dN2 = _add(dN2, _mul(A[5, 2], N5))
    dN2 = _add(dN2, _mul(A[6, 2], N6))
    dN2 = _add(dN2, _mul(A[7, 2], N7))
    dN2 = _add(dN2, _mul(A[8, 2], N8))
    dN2 = _add(dN2, _mul(A[9, 2], N9))
    dN2 = _add(dN2, _mul(A[10, 2], N10))
    dN2 = _add(dN2, _mul(A[11, 2], N11))
    dN2 = _add(dN2, _mul(Gamma[2], N3))
    dN2 = _sub(dN2, _mul(_add(_add(A[2, 0], A[2, 1]), Gamma[1]), N2))
    dN2 = _add(dN2, _mul(we42, N4))
    dN2 = _add(dN2, _mul(k4429, _square(N4)))

    dN3 = _mul(A[4, 3], N4)
    dN3 = _add(dN3, _mul(A[5, 3], N5))
    dN3 = _add(dN3, _mul(A[6, 3], N6))
    dN3 = _add(dN3, _mul(A[7, 3], N7))
    dN3 = _add(dN3, _mul(A[8, 3], N8))
    dN3 = _add(dN3, _mul(A[9, 3], N9))
    dN3 = _add(dN3, _mul(A[10, 3], N10))
    dN3 = _add(dN3, _mul(A[11, 3], N11))
    dN3 = _add(dN3, _mul(Gamma[3], N4))
    dN3 = _sub(dN3, _mul(_add(_add(_add(A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), N3))
    dN3 = _add(dN3, _mul(wa03, N0))
    dN3 = _add(dN3, _mul(k4438, _square(N4)))
    dN3 = _add(dN3, _mul(_mul(_mul(2, k4033), N0), N4))

    dN4 = _mul(A[5, 4], N5)
    dN4 = _add(dN4, _mul(A[6, 4], N6))
    dN4 = _add(dN4, _mul(A[7, 4], N7))
    dN4 = _add(dN4, _mul(A[8, 4], N8))
    dN4 = _add(dN4, _mul(A[9, 4], N9))
    dN4 = _add(dN4, _mul(A[10, 4], N10))
    dN4 = _add(dN4, _mul(A[11, 4], N11))
    dN4 = _add(dN4, _mul(Gamma[4], N5))
    dN4 = _sub(dN4, _mul(_add(_add(_add(_add(A[4, 0], A[4, 1]), A[4, 2]), A[4, 3]), Gamma[3]), N4))
    dN4 = _sub(dN4, _mul(we40, N4))
    dN4 = _sub(dN4, _mul(we41, N4))
    dN4 = _sub(dN4, _mul(we42, N4))
    dN4 = _add(dN4, _mul(wa04, N0))
    dN4 = _sub(dN4, _mul(wa49, N4))
    dN4 = _sub(dN4, _mul(_mul(2, _add(_add(_add(k4438, k4429), k440110), k440011)), _square(N4)))
    dN4 = _sub(dN4, _mul(_mul(k4033, N0), N4))

    dN5 = _mul(A[6, 5], N6)
    dN5 = _add(dN5, _mul(A[7, 5], N7))
    dN5 = _add(dN5, _mul(A[8, 5], N8))
    dN5 = _add(dN5, _mul(A[9, 5], N9))
    dN5 = _add(dN5, _mul(A[10, 5], N10))
    dN5 = _add(dN5, _mul(A[11, 5], N11))
    dN5 = _add(dN5, _mul(Gamma[5], N6))
    loss = A[5, 0]
    loss = _add(loss, A[5, 1])
    loss = _add(loss, A[5, 2])
    loss = _add(loss, A[5, 3])
    loss = _add(loss, A[5, 4])
    loss = _add(loss, Gamma[4])
    dN5 = _sub(dN5, _mul(loss, N5))
    dN5 = _add(dN5, _mul(wa05, N0))

    dN6 = _mul(A[7, 6], N7)
    dN6 = _add(dN6, _mul(A[8, 6], N8))
    dN6 = _add(dN6, _mul(A[9, 6], N9))
    dN6 = _add(dN6, _mul(A[10, 6], N10))
    dN6 = _add(dN6, _mul(A[11, 6], N11))
    dN6 = _add(dN6, _mul(Gamma[6], N7))
    loss = A[6, 0]
    loss = _add(loss, A[6, 1])
    loss = _add(loss, A[6, 2])
    loss = _add(loss, A[6, 3])
    loss = _add(loss, A[6, 4])
    loss = _add(loss, A[6, 5])
    loss = _add(loss, Gamma[5])
    dN6 = _sub(dN6, _mul(loss, N6))
    dN6 = _add(dN6, _mul(wa06, N0))

    dN7 = _mul(A[8, 7], N8)
    dN7 = _add(dN7, _mul(A[9, 7], N9))
    dN7 = _add(dN7, _mul(A[10, 7], N10))
    dN7 = _add(dN7, _mul(A[11, 7], N11))
    dN7 = _add(dN7, _mul(Gamma[7], N8))
    loss = A[7, 0]
    loss = _add(loss, A[7, 1])
    loss = _add(loss, A[7, 2])
    loss = _add(loss, A[7, 3])
    loss = _add(loss, A[7, 4])
    loss = _add(loss, A[7, 5])
    loss = _add(loss, A[7, 6])
    loss = _add(loss, Gamma[6])
    dN7 = _sub(dN7, _mul(loss, N7))
    dN7 = _add(dN7, _mul(wa07, N0))

    dN8 = _mul(A[9, 8], N9)
    dN8 = _add(dN8, _mul(A[10, 8], N10))
    dN8 = _add(dN8, _mul(A[11, 8], N11))
    dN8 = _add(dN8, _mul(Gamma[8], N9))
    loss = A[8, 0]
    loss = _add(loss, A[8, 1])
    loss = _add(loss, A[8, 2])
    loss = _add(loss, A[8, 3])
    loss = _add(loss, A[8, 4])
    loss = _add(loss, A[8, 5])
    loss = _add(loss, A[8, 6])
    loss = _add(loss, A[8, 7])
    loss = _add(loss, Gamma[7])
    dN8 = _sub(dN8, _mul(loss, N8))
    dN8 = _add(dN8, _mul(wa08, N0))
    dN8 = _add(dN8, _mul(k4438, _square(N4)))

    dN9 = _mul(A[10, 9], N10)
    dN9 = _add(dN9, _mul(A[11, 9], N11))
    dN9 = _add(dN9, _mul(Gamma[9], N10))
    loss = A[9, 0]
    loss = _add(loss, A[9, 1])
    loss = _add(loss, A[9, 2])
    loss = _add(loss, A[9, 3])
    loss = _add(loss, A[9, 4])
    loss = _add(loss, A[9, 5])
    loss = _add(loss, A[9, 6])
    loss = _add(loss, A[9, 7])
    loss = _add(loss, A[9, 8])
    loss = _add(loss, Gamma[8])
    dN9 = _sub(dN9, _mul(loss, N9))
    dN9 = _add(dN9, _mul(wa09, N0))
    dN9 = _add(dN9, _mul(wa49, N4))
    dN9 = _add(dN9, _mul(k4429, _square(N4)))

    dN10 = _mul(A[11, 10], N11)
    dN10 = _add(dN10, _mul(Gamma[10], N11))
    loss = A[10, 0]
    loss = _add(loss, A[10, 1])
    loss = _add(loss, A[10, 2])
    loss = _add(loss, A[10, 3])
    loss = _add(loss, A[10, 4])
    loss = _add(loss, A[10, 5])
    loss = _add(loss, A[10, 6])
    loss = _add(loss, A[10, 7])
    loss = _add(loss, A[10, 8])
    loss = _add(loss, A[10, 9])
    loss = _add(loss, Gamma[9])
    dN10 = _sub(dN10, _mul(loss, N10))
    dN10 = _add(dN10, _mul(wa0010, N0))
    dN10 = _add(dN10, _mul(k440110, _square(N4)))

    loss = A[11, 0]
    loss = _add(loss, A[11, 1])
    loss = _add(loss, A[11, 2])
    loss = _add(loss, A[11, 3])
    loss = _add(loss, A[11, 4])
    loss = _add(loss, A[11, 5])
    loss = _add(loss, A[11, 6])
    loss = _add(loss, A[11, 7])
    loss = _add(loss, A[11, 8])
    loss = _add(loss, A[11, 9])
    loss = _add(loss, A[11, 10])
    loss = _add(loss, Gamma[10])
    dN11 = _mul(-loss, N11)
    dN11 = _add(dN11, _mul(wa0011, N0))
    dN11 = _add(dN11, _mul(k440011, _square(N4)))

    return _cat((dN1, dN2, dN3, dN4, dN5, dN6, dN7, dN8, dN9, dN10, dN11), axis=0)


@np.errstate(invalid="ignore", over="ignore")
def J(N, N_total, A, Gamma, kijkl, R):
    N0, (N4,), A, Gamma, couplings, channels, rates = _inputs(
        N, N_total, A, Gamma, kijkl, R, (3,)
    )
    _mul, _add, _sub = _select_operators(N, N_total, A, Gamma, kijkl, R)
    k4438, k4429, k440110, k440011, k4033 = couplings
    (wa0011, wa0010, wa09, wa08, wa07, wa06, wa05, wa04, wa03,
     wa49, we40, we41, we42) = channels

    d1_1 = _sub(-A[1, 0], Gamma[0])
    d1_2 = _add(A[2, 1], Gamma[1])
    d1_3 = A[3, 1]
    d1_4 = _add(_add(A[4, 1], we41), _mul(_mul(2, N4), k440110))
    d1_5 = A[5, 1]
    d1_6 = A[6, 1]
    d1_7 = A[7, 1]
    d1_8 = A[8, 1]
    d1_9 = A[9, 1]
    d1_10 = A[10, 1]
    d1_11 = A[11, 1]

    d2_2 = _sub(_sub(-A[2, 0], A[2, 1]), Gamma[1])
    d2_3 = _add(A[3, 2], Gamma[2])
    d2_4 = _add(_add(A[4, 2], we42), _mul(_mul(2, N4), k4429))
    d2_5 = A[5, 2]
    d2_6 = A[6, 2]
    d2_7 = A[7, 2]
    d2_8 = A[8, 2]
    d2_9 = A[9, 2]
    d2_10 = A[10, 2]
    d2_11 = A[11, 2]

    d3_1 = _sub(-wa03, _mul(_mul(2, N4), k4033))
    d3_2 = _sub(-wa03, _mul(_mul(2, N4), k4033))
    d3_3 = _sub(_sub(_sub(_sub(_sub(-A[3, 0], A[3, 1]), A[3, 2]), Gamma[2]), wa03), _mul(_mul(2, N4), k4033))
    d3_4 = A[4, 3]
    d3_4 = _add(d3_4, Gamma[3])
    d3_4 = _sub(d3_4, wa03)
    d3_4 = _add(d3_4, _mul(_mul(2, N4), k4438))
    d3_4 = _add(d3_4, _mul(_mul(2, k4033), _sub(N0, N4)))
    d3_5 = _sub(_sub(A[5, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_6 = _sub(_sub(A[6, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_7 = _sub(_sub(A[7, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_8 = _sub(_sub(A[8, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_9 = _sub(_sub(A[9, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_10 = _sub(_sub(A[10, 3], wa03), _mul(_mul(2, N4), k4033))
    d3_11 = _sub(_sub(A[11, 3], wa03), _mul(_mul(2, N4), k4033))

    d4_1 = _sub(_mul(N4, k4033), wa04)
    d4_2 = _sub(_mul(N4, k4033), wa04)
    d4_3 = _sub(_mul(N4, k4033), wa04)
    d4_4 = _mul(_sub(N4, N0), k4033)
    d4_4 = _sub(d4_4, A[4, 1])
    d4_4 = _sub(d4_4, A[4, 2])
    d4_4 = _sub(d4_4, A[4, 3])
    d4_4 = _sub(d4_4, Gamma[3])
    d4_4 = _sub(d4_4, wa04)
    d4_4 = _sub(d4_4, wa49)
    d4_4 = _sub(d4_4, we40)
    d4_4 = _sub(d4_4, we41)
    d4_4 = _sub(d4_4, we42)
    d4_4 = _sub(d4_4, A[4, 0])
    loss = _mul(2, N4)
    d4_4 = _sub(d4_4, _mul(loss, _add(_add(_add(_mul(2, k4429), _mul(2, k4438)), _mul(2, k440011)), _mul(2, k440110))))
    d4_5 = _add(_sub(_add(A[5, 4], Gamma[4]), wa04), _mul(N4, k4033))
    d4_6 = _add(_sub(A[6, 4], wa04), _mul(N4, k4033))
    d4_7 = _add(_sub(A[7, 4], wa04), _mul(N4, k4033))
    d4_8 = _add(_sub(A[8, 4], wa04), _mul(N4, k4033))
    d4_9 = _add(_sub(A[9, 4], wa04), _mul(N4, k4033))
    d4_10 = _add(_sub(A[10, 4], wa04), _mul(N4, k4033))
    d4_11 = _add(_sub(A[11, 4], wa04), _mul(N4, k4033))

    d5_1 = -wa05
    d5_2 = -wa05
    d5_3 = -wa05
    d5_4 = -wa05
    d5_5 = _sub(_sub(_sub(_sub(_sub(_sub(-A[5, 0], A[5, 1]), A[5, 2]), A[5, 3]), A[5, 4]), Gamma[4]), wa05)
    d5_6 = _sub(_add(A[6, 5], Gamma[5]), wa05)
    d5_7 = _sub(A[7, 5], wa05)
    d5_8 = _sub(A[8, 5], wa05)
    d5_9 = _sub(A[9, 5], wa05)
    d5_10 = _sub(A[10, 5], wa05)
    d5_11 = _sub(A[11, 5], wa05)

    d6_1 = -wa06
    d6_2 = -wa06
    d6_3 = -wa06
    d6_4 = -wa06
    d6_5 = -wa06
    d6_6 = -A[6, 0]
    d6_6 = _sub(d6_6, A[6, 1])
    d6_6 = _sub(d6_6, A[6, 2])
    d6_6 = _sub(d6_6, A[6, 3])
    d6_6 = _sub(d6_6, A[6, 4])
    d6_6 = _sub(d6_6, A[6, 5])
    d6_6 = _sub(d6_6, Gamma[5])
    d6_6 = _sub(d6_6, wa06)
    d6_7 = _sub(_add(A[7, 6], Gamma[6]), wa06)
    d6_8 = _sub(A[8, 6], wa06)
    d6_9 = _sub(A[9, 6], wa06)
    d6_10 = _sub(A[10, 6], wa06)
    d6_11 = _sub(A[11, 6], wa06)

    d7_1 = -wa07
    d7_2 = -wa07
    d7_3 = -wa07
    d7_4 = -wa07
    d7_5 = -wa07
    d7_6 = -wa07
    d7_7 = -A[7, 0]
    d7_7 = _sub(d7_7, A[7, 1])
    d7_7 = _sub(d7_7, A[7, 2])
    d7_7 = _sub(d7_7, A[7, 3])
    d7_7 = _sub(d7_7, A[7, 4])
    d7_7 = _sub(d7_7, A[7, 5])
    d7_7 = _sub(d7_7, A[7, 6])
    d7_7 = _sub(d7_7, Gamma[6])
    d7_7 = _sub(d7_7, wa07)
    d7_8 = _sub(_add(A[8, 7], Gamma[7]), wa07)
    d7_9 = _sub(A[9, 7], wa07)
    d7_10 = _sub(A[10, 7], wa07)
    d7_11 = _sub(A[11, 7], wa07)

    d8_1 = -wa08
    d8_2 = -wa08
    d8_3 = -wa08
    d8_4 = _sub(_mul(_mul(2, N4), k4438), wa08)
    d8_5 = -wa08
    d8_6 = -wa08
    d8_7 = -wa08
    d8_8 = -A[8, 0]
    d8_8 = _sub(d8_8, A[8, 1])
    d8_8 = _sub(d8_8, A[8, 2])
    d8_8 = _sub(d8_8, A[8, 3])
    d8_8 = _sub(d8_8, A[8, 4])
    d8_8 = _sub(d8_8, A[8, 5])
    d8_8 = _sub(d8_8, A[8, 6])
    d8_8 = _sub(d8_8, A[8, 7])
    d8_8 = _sub(d8_8, Gamma[7])
    d8_8 = _sub(d8_8, wa08)
    d8_9 = _sub(_add(A[9, 8], Gamma[8]), wa08)
    d8_10 = _sub(A[10, 8], wa08)
    d8_11 = _sub(A[11, 8], wa08)

    d9_1 = -wa09
    d9_2 = -wa09
    d9_3 = -wa09
    d9_4 = _add(_sub(wa49, wa09), _mul(_mul(2, N4), k4429))
    d9_5 = -wa09
    d9_6 = -wa09
    d9_7 = -wa09
    d9_8 = -wa09
    d9_9 = -A[9, 0]
    d9_9 = _sub(d9_9, A[9, 1])
    d9_9 = _sub(d9_9, A[9, 2])
    d9_9 = _sub(d9_9, A[9, 3])
    d9_9 = _sub(d9_9, A[9, 4])
    d9_9 = _sub(d9_9, A[9, 5])
    d9_9 = _sub(d9_9, A[9, 6])
    d9_9 = _sub(d9_9, A[9, 7])
    d9_9 = _sub(d9_9, A[9, 8])
    d9_9 = _sub(d9_9, Gamma[8])
    d9_9 = _sub(d9_9, wa09)
    d9_10 = _sub(_add(A[10, 9], Gamma[9]), wa09)
    d9_11 = _sub(A[11, 9], wa09)

    d10_1 = -wa0010
    d10_2 = -wa0010
    d10_3 = -wa0010
    d10_4 = _sub(_mul(_mul(2, N4), k440110), wa0010)
    d10_5 = -wa0010
    d10_6 = -wa0010
    d10_7 = -wa0010
    d10_8 = -wa0010
    d10_9 = -wa0010
    d10_10 = -A[10, 0]
    d10_10 = _sub(d10_10, A[10, 1])
    d10_10 = _sub(d10_10, A[10, 2])
    d10_10 = _sub(d10_10, A[10, 3])
    d10_10 = _sub(d10_10, A[10, 4])
    d10_10 = _sub(d10_10, A[10, 5])
    d10_10 = _sub(d10_10, A[10, 6])
    d10_10 = _sub(d10_10, A[10, 7])
    d10_10 = _sub(d10_10, A[10, 8])
    d10_10 = _sub(d10_10, A[10, 9])
    d10_10 = _sub(d10_10, Gamma[9])
    d10_10 = _sub(d10_10, wa0010)
    d10_11 = _sub(_add(A[11, 10], Gamma[10]), wa0010)

    d11_1 = -wa0011
    d11_2 = -wa0011
    d11_3 = -wa0011
    d11_4 = _sub(_mul(_mul(2, N4), k440011), wa0011)
    d11_5 = -wa0011
    d11_6 = -wa0011
    d11_7 = -wa0011
    d11_8 = -wa0011
    d11_9 = -wa0011
    d11_10 = -wa0011
    d11_11 = -A[11, 0]
    d11_11 = _sub(d11_11, A[11, 1])
    d11_11 = _sub(d11_11, A[11, 2])
    d11_11 = _sub(d11_11, A[11, 3])
    d11_11 = _sub(d11_11, A[11, 4])
    d11_11 = _sub(d11_11, A[11, 5])
    d11_11 = _sub(d11_11, A[11, 6])
    d11_11 = _sub(d11_11, A[11, 7])
    d11_11 = _sub(d11_11, A[11, 8])
    d11_11 = _sub(d11_11, A[11, 9])
    d11_11 = _sub(d11_11, A[11, 10])
    d11_11 = _sub(d11_11, Gamma[10])
    d11_11 = _sub(d11_11, wa0011)

    # Nineteen rate-free cells and the zero cell follow the R axes only.
    shape = (1, 1, rates.shape[2], rates.shape[3], 1, 1, 1, rates.shape[7])
    d1_1, d1_2, d1_3, d1_5, d1_6, d1_7, d1_8, d1_9, d1_10, d1_11 = _repeat(
        shape, d1_1, d1_2, d1_3, d1_5, d1_6, d1_7, d1_8, d1_9, d1_10, d1_11)
    d2_1 = np.zeros(shape)
    d2_2, d2_3, d2_5, d2_6, d2_7, d2_8, d2_9, d2_10, d2_11 = _repeat(
        shape, d2_2, d2_3, d2_5, d2_6, d2_7, d2_8, d2_9, d2_10, d2_11)

    rows = (
        (d1_1, d1_2, d1_3, d1_4, d1_5, d1_6,
         d1_7, d1_8, d1_9, d1_10, d1_11),
        (d2_1, d2_2, d2_3, d2_4, d2_5, d2_6,
         d2_7, d2_8, d2_9, d2_10, d2_11),
        (d3_1, d3_2, d3_3, d3_4, d3_5, d3_6,
         d3_7, d3_8, d3_9, d3_10, d3_11),
        (d4_1, d4_2, d4_3, d4_4, d4_5, d4_6,
         d4_7, d4_8, d4_9, d4_10, d4_11),
        (d5_1, d5_2, d5_3, d5_4, d5_5, d5_6,
         d5_7, d5_8, d5_9, d5_10, d5_11),
        (d6_1, d6_2, d6_3, d6_4, d6_5, d6_6,
         d6_7, d6_8, d6_9, d6_10, d6_11),
        (d7_1, d7_2, d7_3, d7_4, d7_5, d7_6,
         d7_7, d7_8, d7_9, d7_10, d7_11),
        (d8_1, d8_2, d8_3, d8_4, d8_5, d8_6,
         d8_7, d8_8, d8_9, d8_10, d8_11),
        (d9_1, d9_2, d9_3, d9_4, d9_5, d9_6,
         d9_7, d9_8, d9_9, d9_10, d9_11),
        (d10_1, d10_2, d10_3, d10_4, d10_5, d10_6,
         d10_7, d10_8, d10_9, d10_10, d10_11),
        (d11_1, d11_2, d11_3, d11_4, d11_5, d11_6,
         d11_7, d11_8, d11_9, d11_10, d11_11),
    )
    return _cat(tuple(_cat(row, axis=1) for row in rows), axis=0)


def FJ_Nd():
    """Return Cornell's ordered neodymium population/Jacobian container."""
    return {"F": F, "J": J}


__all__ = ["FJ_Nd"]
