"""Literal port of Cornell's plotter of beta and its centred differences.

GPL-v3 lineage.  Contract: docs/contracts/cornell-plotter-beta.md.
The script draws the curves; here they are returned.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ._octave_rounding import angle, magnitude, phasor
from .cross_sections import _interpolated
from .fibre_building import _linspace, _num2str, _read, _round

_SPEED = 2.99792458e-4  # m/ps
_WEIGHTS = (
    (-1 / 2, 0, 1 / 2),
    (1, -2, 1),
    (-1 / 2, 1, 0, -1, 1 / 2),
    (1, -4, 6, -4, 1),
    (-1 / 2, 2, -5 / 2, 0, 5 / 2, -2, 1 / 2),
    (1, -6, 15, -20, 15, -6, 1),
)


def _grid(Nf, lambda0, freq_range):
    """Frequencies in THz, rising, and their wavelengths in um."""

    if freq_range == 0:
        raise ValueError("Cannot calculate dispersion with only one frequency point")
    if Nf != int(Nf) or Nf < 3:
        raise NotImplementedError("only three frequencies or more are ported")
    f = _linspace(_SPEED / lambda0 - freq_range / 2, _SPEED / lambda0 + freq_range / 2,
                  int(Nf))
    if np.any(f == 0) or not np.all(np.isfinite(f)):
        raise NotImplementedError("a zero frequency has no wavelength")
    return f, _SPEED / f * 1e6


def _unwrapped(phase):
    """Octave's ``unwrap(phase, [], 1)``."""

    turn = 2 * math.pi
    back = np.concatenate((phase[:1], phase[:-1])) - phase
    turns = np.asarray(
        np.frompyfunc(_round, 1, 1)(np.abs(back) / turn), dtype=np.float64) * turn
    turns = turns * ((back > math.pi).astype(float) - (back < -math.pi))
    return phase + np.add.accumulate(turns, axis=0)


def _resampled(points, columns, wanted):
    return np.stack(
        [_interpolated(points, column, wanted) for column in columns.T], axis=1)


def beta_derivatives(n_calc, lambda0, freq_range, num_disp_orders=3):
    """Differentiate beta by centred differences, for each mode and each order.

    ``n_calc`` holds the effective indices, rising frequencies by modes.  The
    result holds one entry per order from zero: ``omega_full`` in rad/ps,
    ``wavelength_full`` in um and ``beta_full`` in fs^n/mm.
    """

    n_calc = np.asarray(n_calc)
    if n_calc.ndim != 2:
        raise NotImplementedError("indices are an array, frequencies by modes")
    if num_disp_orders != int(num_disp_orders) or num_disp_orders < 0:
        raise NotImplementedError("the number of orders is a whole number")
    if not np.all(np.isfinite(n_calc)):
        raise NotImplementedError("only finite indices are ported")
    orders, count = int(num_disp_orders), len(n_calc)
    f, wavelength = _grid(count, lambda0, freq_range)
    w = (2 * math.pi * f)[:, None]
    if np.iscomplexobj(n_calc) and np.any(n_calc.imag):
        beta = np.empty(n_calc.shape, dtype=np.complex128)
        beta.real = n_calc.real * w / _SPEED
        beta.imag = n_calc.imag * w / _SPEED
    else:
        beta = n_calc.real * w / _SPEED

    f_calc = _SPEED / wavelength * 1e6
    f = _linspace(f_calc[-1], f_calc[0], count)  # falling from here on
    beta_size = _resampled(f_calc, magnitude(beta), f)
    phase = _resampled(f_calc, _unwrapped(angle(beta)), f)
    beta = beta_size * phasor(phase).real

    omega = 2 * math.pi * f
    domega = 2 * math.pi * (f[1] - f[0])
    if orders > len(_WEIGHTS):
        raise IndexError("the source stops on an order above six")
    omega_full, beta_full = [omega], [beta]
    for order in range(1, orders + 1):
        weights = _WEIGHTS[order - 1]
        margin = len(weights) // 2
        left = max(0, count - 2 * margin)
        omega_full.append(omega[margin:margin + left])
        value = weights[0] * beta[:left]
        for shift, weight in enumerate(weights[1:], start=1):
            value = value + weight * beta[shift:shift + left]
        beta_full.append(value / math.pow(domega, order))
    return {
        "omega_full": omega_full,
        "wavelength_full": [2 * math.pi * _SPEED / one * 1e6 for one in omega_full],
        "beta_full": [one * math.pow(10, 3 * (order + 1) - 6)
                      for order, one in enumerate(beta_full)],
    }


def plotter_beta(folder, *, Nf=10, lambda0=1030e-9, freq_range=100, modes_list=(1,),
                 num_disp_orders=3):
    """Read the modes that ``solve_for_modes`` stored and differentiate beta."""

    _, wavelength = _grid(Nf, lambda0, freq_range)
    folder = Path(folder)
    n_calc = np.array([
        [_read(folder / f"mode{_num2str(mode)}wavelength{_num2str(_round(one * 1e4))}",
               "neff").item() for mode in np.ravel(modes_list)]
        for one in wavelength
    ])
    return beta_derivatives(n_calc, lambda0, freq_range, num_disp_orders)


__all__ = ["beta_derivatives", "plotter_beta"]
