"""Literal NumPy port of Cornell remove_betans up to MATLAB findpeaks."""

from __future__ import annotations

import numpy as np

from .parabolic_fit import _octave_polyval
from .spectral_phase import (
    _centred_spectrum, _octave_unwrap, _pulse_center, characterize_spectral_phase,
)


_MISSING = object()


def _findpeaks_widths(values, positions, MinPeakHeight, WidthReference):
    raise NotImplementedError("MATLAB-compatible findpeaks unavailable")


def _interpolate(values, queries):
    """Octave interp1 on the implicit grid 1:size(values,1), column by column."""
    grid = np.arange(1, values.shape[0] + 1)
    return np.column_stack([np.interp(queries, grid, column) for column in values.T])


def remove_betans(At, n_remove, n_all_fit, num_interp_points=_MISSING, t=_MISSING, verbose=_MISSING):
    """Return the field without the fitted phase orders up to ``n_remove``.

    Three or four arguments return the field alone. Five or six arguments
    need MATLAB's findpeaks and raise NotImplementedError.
    """
    At = np.asarray(At)
    n_remove, n_all_fit = (int(np.asarray(value).item()) for value in (n_remove, n_all_fit))
    if num_interp_points is _MISSING:
        num_interp_points = 0
    num_interp_points = np.asarray(num_interp_points).item()

    Nt = At.shape[0]
    interp_idx = np.linspace(1, Nt, int((num_interp_points + 1) * (Nt - 1) + 1))
    if num_interp_points != 0:
        phase = _interpolate(_octave_unwrap(np.angle(At)), interp_idx)
        At = _interpolate(np.abs(At), interp_idx) * np.exp(1j * phase)
        # Kept as in the source: Nt still counts the original samples below.
        np.broadcast_shapes((Nt, 1), At.shape)

    Aw_noTOffset, phase_shift = _centred_spectrum(At, _pulse_center(At))

    # The fit is made on sample numbers, not on frequencies.
    samples = np.arange(1, At.shape[0] + 1, dtype=float)[:, None]
    p, s, mu = characterize_spectral_phase(samples, At, n_all_fit)[2]
    kept = n_all_fit - n_remove
    if kept > p.shape[1]:
        raise IndexError(f"index {kept} is out of bounds for {p.shape[1]} coefficients")
    p = np.concatenate((p[:, :max(kept, 0)], np.zeros((1, max(n_remove + 1, 0)))), axis=1)
    phase_no_betans, _ = _octave_polyval(p, 2 * np.pi * samples, s, mu)
    dechirped_field = np.fft.fft(
        np.fft.ifftshift(np.abs(Aw_noTOffset) * np.exp(1j * phase_no_betans), axes=0)
        * np.exp(1j * phase_shift), axis=0)
    if t is _MISSING:
        return dechirped_field

    t_interp = _interpolate(np.asarray(t).reshape(-1, 1, order="F"), interp_idx)
    pulse_FWHM, dechirped_FWHM = np.zeros((1, 1)), np.zeros((1, 1))
    power = np.abs(At) ** 2
    pulse_FWHM[0, 0] = _findpeaks_widths(
        power, t_interp * 1e3, MinPeakHeight=np.max(power) / 1.01, WidthReference="halfheight")[0]
    power = np.abs(dechirped_field) ** 2
    dechirped_FWHM[0, 0] = np.asarray(_findpeaks_widths(
        power, t_interp * 1e3, MinPeakHeight=np.max(power) / 1.0001, WidthReference="halfheight")).item()
    if verbose is _MISSING:
        # Kept as in the source: the documented five-argument call never defines it.
        raise NameError("'verbose' undefined")
    if np.asarray(verbose).item():
        raise NotImplementedError("Cornell dechirping figure is outside this port")
    return dechirped_field, t_interp, dechirped_FWHM, pulse_FWHM


__all__ = ["remove_betans"]
