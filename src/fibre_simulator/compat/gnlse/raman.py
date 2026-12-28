"""Raman responses from the pinned ``gnlse-python`` snapshot.

The expressions, evaluation order, causal masking and discrete normalization
are compatibility constraints.  In particular, exponentials are evaluated at
negative times before those samples are set to zero.
"""

from __future__ import annotations

import numpy as np


def raman_blowwood(T):
    """Return the native Blow-Wood fractional share and response."""

    fr = 0.18
    tau1 = 0.0122
    tau2 = 0.032
    ha = (tau1**2 + tau2**2) / tau1 / (tau2**2) * np.exp(-T / tau2) * np.sin(
        T / tau1
    )
    RT = ha
    RT[T < 0] = 0
    return fr, RT


def raman_holltrell(T):
    """Return the native Hollenbeck-Cantrell multi-component response."""

    fr = 0.2
    c = 299792458 * 1e-3

    CP = np.array(
        [
            56.25,
            100.0,
            231.25,
            362.5,
            463.0,
            497.0,
            611.5,
            691.67,
            793.67,
            835.5,
            930.0,
            1080.0,
            1215.0,
        ]
    )
    A = np.array(
        [
            1.0,
            11.40,
            36.67,
            67.67,
            74.0,
            4.5,
            6.8,
            4.6,
            4.2,
            4.5,
            2.7,
            3.1,
            3.0,
        ]
    )
    Gauss = np.array(
        [
            52.10,
            110.42,
            175.00,
            162.50,
            135.33,
            24.5,
            41.5,
            155.00,
            59.5,
            64.3,
            150.0,
            91.0,
            160.0,
        ]
    )
    Lorentz = np.array(
        [
            17.37,
            38.81,
            58.33,
            54.17,
            45.11,
            8.17,
            13.83,
            51.67,
            19.83,
            21.43,
            50.00,
            30.33,
            53.33,
        ]
    )

    w = 1e-7 * 2 * np.pi * c * CP
    L = 1e-7 * np.pi * c * Gauss
    gamma = 1e-7 * np.pi * c * Lorentz

    RT = np.zeros_like(T)
    for i in range(len(A)):
        RT += A[i] * np.exp(-gamma[i] * T) * np.exp(
            (-L[i] ** 2 * T**2) / 4
        ) * np.sin(w[i] * T)

    RT[T < 0] = 0
    dt = T[1] - T[0]
    RT = RT / (np.sum(RT) * dt)
    return fr, RT


def raman_linagrawal(T):
    """Return the native Lin-Agrawal fractional share and response."""

    fr = 0.245
    tau1 = 0.0122
    tau2 = 0.032
    taub = 0.096
    fb = 0.21
    fc = 0.04
    fa = 1 - fb - fc
    ha = (tau1**2 + tau2**2) / tau1 / (tau2**2) * np.exp(-T / tau2) * np.sin(
        T / tau1
    )
    hb = (2 * taub - T) / (taub**2) * np.exp(-T / taub)
    RT = (fa + fc) * ha + fb * hb
    RT[T < 0] = 0
    return fr, RT


__all__ = ["raman_blowwood", "raman_holltrell", "raman_linagrawal"]
