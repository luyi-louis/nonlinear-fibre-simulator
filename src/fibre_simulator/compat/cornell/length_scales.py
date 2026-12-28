"""Literal NumPy port of Cornell characteristic_lengths up to MATLAB findpeaks."""

from __future__ import annotations

import math

import numpy as np


def _findpeaks_widths(values, positions, MinPeakHeight, WidthReference):
    raise NotImplementedError("MATLAB-compatible findpeaks unavailable")


def characteristic_lengths(field_power, t, f0, beta2, Aeff, n2=2.3e-20):
    """Return ``(dispersion_length, nonlinear_length)`` in metres, one per mode.

    Modes with fewer than three nonzero samples give NaN. Any other mode needs
    MATLAB's findpeaks widths and raises NotImplementedError.
    """
    field_power = np.array(field_power, order="F")
    t, f0, beta2, Aeff = (
        np.asarray(value).reshape(-1, order="F") for value in (t, f0, beta2, Aeff)
    )
    n2 = np.asarray(n2).item()
    num_modes = field_power.shape[1]
    nonlinear_length = np.zeros((1, num_modes))
    dispersion_length = np.zeros((1, num_modes))
    for n in range(num_modes):
        power = field_power[:, n]
        if np.count_nonzero(power) < 3:
            nonlinear_length[0, n] = np.nan
            dispersion_length[0, n] = np.nan
            continue
        lower_bound_ratio = 2.2
        power[np.abs(power) < np.max(power) / lower_bound_ratio] = 0
        nonzero = np.flatnonzero(power)
        selected = slice(nonzero[0], nonzero[-1] + 1)
        intensity_n, t_n = power[selected, None], t[selected, None]

        c = 2.99792458e-4  # m/ps
        w0 = 2 * math.pi * (f0[n] if f0.size != 1 else f0[0])
        nonlin_const = n2 * w0 / c
        gamma = nonlin_const / Aeff[n]

        P0 = np.max(intensity_n)
        threshold = np.max(intensity_n) / intensity_n.dtype.type(1.001)
        T_fwhm = np.sum(_findpeaks_widths(
            intensity_n, t_n, MinPeakHeight=threshold, WidthReference="halfheight"))
        T0 = T_fwhm / (2 * math.sqrt(math.log(2)))
        nonlinear_length[0, n] = 1 / (gamma * P0)
        dispersion_length[0, n] = math.pow(T0, 2) / abs(beta2[n])
    return dispersion_length, nonlinear_length


__all__ = ["characteristic_lengths"]
