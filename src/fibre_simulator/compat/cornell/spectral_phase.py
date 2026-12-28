"""Literal port of Cornell characterize_spectral_phase, without its figures.

The fit loses digits: the fourth-order phase of a short pulse keeps only the
first six of the sixteen that enter it.  Every operation is therefore made in
the order and with the rounding of GNU Octave (``_octave_rounding``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import linalg

from . import _octave_rounding as rounding
from . import _step_arithmetic as arithmetic
from .diagnostics import calc_RMS
from .parabolic_fit import _octave_polyval


def _ordered_sum(values):
    return np.cumsum(values)[-1]


def _norm(values):
    """Octave's two-norm: the largest value is set apart, the ratios are squared and added."""
    scale, total = 0.0, 1.0
    for value in np.abs(values).tolist():
        if value == scale:
            total += 1
        elif scale < value:
            ratio = scale / value
            total = total * (ratio * ratio) + 1
            scale = value
        elif value != 0:
            ratio = value / scale
            total += ratio * ratio
    return scale * math.sqrt(total)


def _inverse(positive):
    """``cholinv``: Cholesky factor, then inverse from the factor, upper half copied below."""
    factor, failed = linalg.lapack.dpotrf(positive)
    if failed:
        raise linalg.LinAlgError("not positive definite")
    upper = np.triu(linalg.lapack.dpotri(factor)[0])
    return upper + np.triu(upper, 1).T


def _polyfit(x, y, degree):
    """Reproduce Octave 8.4.0's centred ``[p, s, mu] = polyfit(x, y, degree)``.

    Finite real columns only. The mean and deviation are accumulated in order:
    a pairwise mean of frequencies near 2000 rad/ps moves the ninth power of
    the centred variable by 2e-11.
    """
    x, y = x.reshape(-1), y.reshape(-1)
    count = x.size
    mean = _ordered_sum(x) / count
    deviation = np.sqrt(_ordered_sum((x - mean) ** 2) / (count - 1))
    centred = (x - mean) / deviation
    columns = [np.ones(count)]
    for _ in range(degree):  # Octave's vander multiplies, it does not raise to a power
        columns.append(columns[-1] * centred)
    X = np.asfortranarray(np.column_stack(columns[::-1]))
    used = np.ones(degree + 1, dtype=bool)
    effective = degree
    if degree >= count:
        warnings.warn(
            "polyfit: degree of polynomial N is >= number of data points; "
            "solution is not unique", RuntimeWarning)
        effective = count
        used[:degree + 1 - count] = False
    v = np.asfortranarray(X[:, used])
    q, r, pivot = linalg.qr(v, mode="economic", pivoting=True)
    selected = np.empty(v.shape[1])
    # Column-major, as Octave: SciPy's solver would otherwise solve the transposed system.
    r = np.asfortranarray(r)
    selected[pivot] = linalg.lapack.dtrtrs(r, q.T @ y)[0]
    fitted = v @ selected
    try:
        covariance = _inverse(r.T @ r)[np.ix_(pivot, pivot)]
    except linalg.LinAlgError:
        covariance = np.full((effective, effective), np.nan)

    def padded(values):
        full = np.zeros((values.shape[0], degree + 1))
        full[:, used] = values
        return full

    structure = {
        "yf": fitted[:, None], "X": padded(v), "R": padded(r), "C": padded(covariance),
        "df": np.full((1, 1), float(max(0, count - effective - 1))),
        "normr": np.full((1, 1), _norm(fitted - y)),
    }
    return padded(selected[None, :]), structure, np.array([[mean, deviation]])


def _octave_unwrap(phase):
    """Unwrap one column with Octave 8.4.0's rounding and tie rules."""
    if phase.shape[0] == 1:
        return phase
    previous = np.concatenate((phase[:1], phase[:-1]), axis=0)
    difference = previous - phase
    turns = np.floor(np.abs(difference) / (2 * np.pi) + 0.5) * (2 * np.pi)
    steps = turns * ((difference > np.pi).astype(float) - (difference < -np.pi).astype(float))
    return phase + np.cumsum(steps, axis=0)


def _pulse_center(At):
    """Return the intensity barycentre (one-based), allowing a wrapped pulse."""
    Nt = At.shape[0]
    index = np.arange(1, Nt + 1)[:, None]
    power = rounding.power(At)
    peak_position = int(np.argmax(np.sum(power, axis=1))) + 1
    avg_center = _ordered_sum(index * power) / _ordered_sum(power)
    if abs(peak_position - avg_center) > Nt / 4:
        shifted = np.fft.fftshift(power, axes=0)
        avg_center = _ordered_sum(index * shifted) / _ordered_sum(shifted)
        half = Nt // 2
        avg_center = avg_center - half if avg_center >= half + 1 else avg_center + half
    return avg_center


def _centred_spectrum(At, pulse_center):
    Nt = At.shape[0]
    phase_shift = np.fft.ifftshift(
        2 * np.pi * np.arange(1, Nt + 1)[:, None] / Nt * pulse_center, axes=0)
    spectrum = np.fft.fftshift(
        rounding.product(arithmetic.ifft(At), np.exp(-1j * phase_shift)), axes=0)
    return spectrum, phase_shift


def characterize_spectral_phase(f, At, fitted_order=7, verbose=False):
    """Fit the spectral phase; return fs^2, fs^3, ``(p, s, mu)``, fs^4 and THz."""
    f, At = np.asarray(f), np.asarray(At)
    if verbose:
        raise NotImplementedError("Cornell spectral-phase figures are outside this port")
    Nt = At.shape[0]
    if At.size != Nt or At.shape[1] != 1:
        raise ValueError("At can only be (Nt,1) column vector.")
    fitted_order = int(np.asarray(fitted_order).item())

    f0 = np.fft.ifftshift(f, axes=0).reshape(-1, order="F")[0]
    dt = 1 / (np.max(f) - np.min(f))  # ps
    Aw_noTOffset, _ = _centred_spectrum(At, _pulse_center(At))

    # Instantaneous frequency of the pulse centred in the window.
    centred = np.fft.fftshift(arithmetic.fft(np.fft.ifftshift(Aw_noTOffset, axes=0)), axes=0)
    At_phase = _octave_unwrap(rounding.angle(centred))
    pulse_inst_freq = np.full((Nt, 1), np.nan)
    pulse_inst_freq[1:-1] = -(At_phase[2:] - At_phase[:-2]) / (2 * dt) / (2 * np.pi) + f0
    if Nt > 3:  # interp1 reaches its last node from the one before
        t = np.arange(-(Nt // 2), -(Nt // 2) + Nt)[-3:-1] * dt
        before, last = pulse_inst_freq[-3:-1, 0]
        pulse_inst_freq[-2, 0] = (last - before) / (t[1] - t[0]) * (t[1] - t[0]) + before

    # Central part of the spectrum.
    spectrum = rounding.power(Aw_noTOffset)
    threshold_factor = 20
    spectrum[spectrum < np.max(spectrum) / threshold_factor] = 0
    bandwidth, center_f = (value.item() for value in calc_RMS(f, spectrum))
    bandwidth = bandwidth * 2
    center_idx = int(np.argmin(np.abs(f - center_f))) + 1
    points = max(f.shape)
    bandwidth_idx = math.ceil(bandwidth / ((f[-1, 0] - f[0, 0]) / (points - 1)))
    span_idx = math.ceil(bandwidth_idx * 1.5)
    selected = slice(max(1, center_idx - span_idx) - 1, min(points, center_idx + span_idx))
    omega = 2 * np.pi * f[selected]
    Aw_noTOffset = Aw_noTOffset[selected]

    middle, reach = math.ceil(omega.shape[0] / 2), math.floor(bandwidth_idx * 0.7)
    region = slice(max(1, middle - reach) - 1, min(omega.shape[0], middle + reach))

    # Remove the constant and linear phase first, then fit the requested order.
    Aw_phase = _octave_unwrap(rounding.angle(Aw_noTOffset))
    p, s, mu = _polyfit(omega[region], Aw_phase[region], 2)
    fitted_phase, _ = _octave_polyval(p[:, -2:], omega, s, mu)
    Aw_phase = Aw_phase - fitted_phase
    p, s, mu = _polyfit(omega[region], Aw_phase[region], fitted_order)
    _octave_polyval(p, omega, s, mu, prediction=True)

    scale = mu[0, 1]
    if fitted_order < 3:
        raise IndexError(
            f"p({fitted_order - 2}): subscripts must be either integers 1 to (2^63)-1 or logicals")
    quardratic_phase = p[:, fitted_order - 2:fitted_order - 1] / math.pow(scale, 2) * 2 * 1e6
    cubic_phase = p[:, fitted_order - 3:fitted_order - 2] / math.pow(scale, 3) * 6 * 1e9
    if fitted_order >= 4:
        quintic_phase = p[:, fitted_order - 4:fitted_order - 3] / math.pow(scale, 4) * 24 * 1e12
    else:
        quintic_phase = np.zeros((1, 1))
    return quardratic_phase, cubic_phase, (p, s, mu), quintic_phase, pulse_inst_freq


__all__ = ["characterize_spectral_phase"]
