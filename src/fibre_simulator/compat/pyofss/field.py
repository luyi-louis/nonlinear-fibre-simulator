"""Faithful numerical field helpers from the pinned ``pyofss`` source.

The reversed transform and shift names, Python ``max`` normalization and global
counter are intentional compatibility constraints from GPL-3.0-or-later
``pyofss/field.py``.
"""

from __future__ import annotations

import numpy as np
import scipy.fftpack


fft_counter = 0


def temporal_power(A_t, normalise=False):
    P = np.abs(A_t) ** 2

    if normalise:
        P /= max(P)

    return P


def spectral_power(A_t, normalise=False):
    P = np.abs(fft(A_t)) ** 2

    if normalise:
        P /= max(P)

    return ifftshift(P)


def phase(A_t, unwrap=True):
    if unwrap:
        return np.unwrap(np.angle(A_t))
    return np.angle(A_t)


def chirp(A_t, window_nu, unwrap=True):
    if unwrap:
        return -np.gradient(phase(A_t, True)) * window_nu
    return -np.gradient(phase(A_t, False)) * window_nu


def fft(A_t):
    global fft_counter
    fft_counter += 1
    return scipy.fftpack.ifft(A_t)


def ifft(A_nu):
    global fft_counter
    fft_counter += 1
    return scipy.fftpack.fft(A_nu)


def ifftshift(A_nu):
    return scipy.fftpack.fftshift(A_nu)


def fftshift(A_nu):
    return scipy.fftpack.ifftshift(A_nu)


__all__ = [
    "chirp",
    "fft",
    "fft_counter",
    "fftshift",
    "ifft",
    "ifftshift",
    "phase",
    "spectral_power",
    "temporal_power",
]
