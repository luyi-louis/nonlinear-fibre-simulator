"""Literal port of Cornell calc_chirp, with Octave's scalar minimiser and rounding.

MATLAB's fminsearch is not reproduced; see docs/contracts/cornell-calc-chirp.md.
"""

from __future__ import annotations

import math

import numpy as np

from . import _octave_rounding as rounding
from . import _step_arithmetic as arithmetic
from ._octave_elementwise import real_power


_FWHM = 2 * math.sqrt(math.log(2))
_SINGLE = (np.dtype("float32"), np.dtype("complex64"))


def _real_class(*values):
    """Return the native real class of a mixed single/double expression."""
    return np.float32 if any(np.asarray(value).dtype in _SINGLE for value in values) else np.float64


def _ordered_sum(values):
    # Octave accumulates in order; np.sum may use partial sums.
    return np.cumsum(values, axis=0)[-1:]


def _trapz(x, y):
    return 0.5 * _ordered_sum(np.diff(x, axis=0) * (y[1:] + y[:-1]))


def _calc_RMS(x, y):
    x = np.asarray(x)
    if x.shape[0] == 1:
        x = x.T
    area = _trapz(x, y)
    first = _trapz(x, x * y) / area
    second = _trapz(x, x**2 * y) / area
    if first.dtype != np.float64:
        return np.emath.sqrt(second - first**2)
    # One number: Octave raises it with the C library; an array is multiplied by itself.
    return np.emath.sqrt(second - real_power(first, 2))


def _fft(values):
    if np.asarray(values).dtype not in _SINGLE and np.all(np.isfinite(values)):
        return arithmetic.fft(values)
    if np.iscomplexobj(values):
        transformed = np.fft.fft(values, axis=0)
    else:
        # A real input keeps real first and middle terms, NaN included.
        half = np.fft.rfft(values, axis=0)
        mirrored = np.conj(half[1:(np.shape(values)[0] + 1) // 2])[::-1]
        transformed = np.concatenate((half, mirrored), axis=0)
    return transformed.astype(np.complex64) if np.asarray(values).dtype in _SINGLE else transformed


def _summed_power(field):
    if np.asarray(field).dtype not in _SINGLE:
        return np.cumsum(rounding.power(field), axis=1)[:, -1:]
    return np.sum(np.abs(field) ** 2, axis=1, keepdims=True)


def _square(number):
    return math.pow(number, 2) if np.asarray(number).dtype == np.float64 else number**2


def _spectral_centre(Omega, spectrum_amplitude):
    shifted_Omega = np.fft.fftshift(Omega, axes=0)
    power = _summed_power(np.fft.fftshift(spectrum_amplitude, axes=0))
    centre = _trapz(shifted_Omega, shifted_Omega * power) / _trapz(shifted_Omega, power)
    return shifted_Omega, power, _real_class(Omega, spectrum_amplitude)(centre.item())


def _chirped(spectrum_amplitude, C, Omega, omega0):
    factor = 1j * C / 2
    # Octave stores a complex scalar without imaginary part as real.
    phase = (factor if factor.imag else factor.real) * (Omega - omega0) ** 2
    if _real_class(spectrum_amplitude, Omega) is np.float32:
        phase = phase.astype(np.complex64 if np.iscomplexobj(phase) else np.float32)
    elif factor.imag and not factor.real and np.isrealobj(Omega) and np.all(np.isfinite(phase)):
        return _fft(rounding.product(spectrum_amplitude, rounding.phasor(phase.imag)))
    return _fft(spectrum_amplitude * np.exp(phase))


@np.errstate(all="ignore")
def Gaussian(duration, Omega, spectrum_amplitude, chirp_sign):
    """Return the quadratic phase that stretches a Gaussian to ``duration`` (ps)."""
    duration = np.asarray(duration).reshape(-1, order="F")[0]
    Omega, spectrum_amplitude = np.asarray(Omega), np.asarray(spectrum_amplitude)
    shifted_Omega, power, omega0 = _spectral_centre(Omega, spectrum_amplitude)
    real = _real_class(Omega, spectrum_amplitude)
    bandwidth = real(_calc_RMS(shifted_Omega, power).item() * math.sqrt(2) * _FWHM)

    t1 = duration / _FWHM
    w0 = real(bandwidth / _FWHM)
    t0 = real(1 / w0)
    if t1 > t0:
        chirp = real(np.sign(np.asarray(chirp_sign).item()) * t0 * np.sqrt(real(_square(t1) - _square(t0))))
    else:
        chirp = np.float64(0)
    return np.full((1, 1), chirp), _chirped(spectrum_amplitude, chirp, Omega, omega0)


def _find_fwhm(C, time, duration, Omega, omega0, spectrum_amplitude):
    pulse = _summed_power(_chirped(spectrum_amplitude, C, Omega, omega0))
    pulse[pulse < np.max(pulse) / 50] = 0
    pulse_FWHM = np.max(_calc_RMS(time, pulse) * math.sqrt(2) * _FWHM)
    return np.abs(np.asarray(duration) - pulse_FWHM).item()


def _fminsearch(fcn, x0, TolX):
    """Minimise one scalar exactly as Octave 8.4.0 fminsearch (nmsmax, GPL v3)."""
    tolerance_f, limit = 1e-4, 200

    def evaluate(x):
        return -float(np.real(fcn(x)))

    def ordered(vertices, values):
        # Descending order of a stable ascending sort: ties are exchanged,
        # and NaN, last in the ascending order, comes first.
        first, second = values
        keep = second < first or (math.isnan(first) and not math.isnan(second))
        return (vertices, values) if keep else (vertices[::-1], values[::-1])

    x0 = float(x0)
    alpha = max(abs(x0), 1) / math.sqrt(2) * (math.sqrt(2) - 1 + 1)
    vertices, values = ordered((x0, x0 + alpha), (evaluate(x0), evaluate(x0 + alpha)))
    evaluations, iteration = 2, 0
    while True:
        iteration += 1
        if iteration > limit:
            print("Exceeded maximum iterations")
            break
        (best, worst), (f_best, f_worst) = vertices, values
        if evaluations >= limit:
            print("Exceeded maximum number of function evaluations")
            break
        size = abs(worst - best) / max(1, abs(best))
        if size <= TolX and abs(f_best - f_worst) <= tolerance_f:
            break
        reflected = 2 * best - worst
        f_reflected = evaluate(reflected)
        evaluations += 1
        moved, f_moved = reflected, f_reflected
        if f_reflected > f_best:
            expanded = 2 * reflected + (1 - 2) * best
            f_expanded = evaluate(expanded)
            evaluations += 1
            if f_expanded > f_best:
                moved, f_moved = expanded, f_expanded
        else:
            contracted = 0.5 * (reflected if f_reflected > f_worst else worst) + (1 - 0.5) * best
            f_contracted = evaluate(contracted)
            evaluations += 1
            if f_contracted > f_best:
                moved, f_moved = contracted, f_contracted
            else:
                moved = (best + worst) / 2
                f_moved = evaluate(moved)
                evaluations += 1
        vertices, values = ordered((best, moved), (f_best, f_moved))
    return vertices[0], fcn(vertices[0])


@np.errstate(all="ignore")
def General(duration, Omega, spectrum_amplitude, chirp_sign):
    """Return the quadratic phase that brings any pulse to ``duration`` (ps)."""
    duration = np.asarray(duration)
    Omega, spectrum_amplitude = np.asarray(Omega), np.asarray(spectrum_amplitude)
    Nt = max(Omega.shape)
    dt = 2 * math.pi / (np.max(Omega) - np.min(Omega))
    time = (np.arange(math.ceil(-Nt / 2), math.ceil(Nt / 2 - 1) + 1) * dt)[None, :]
    _, _, omega0 = _spectral_centre(Omega, spectrum_amplitude)

    thresholded = spectrum_amplitude.copy()
    amplitude = (np.abs if spectrum_amplitude.dtype in _SINGLE else rounding.magnitude)(spectrum_amplitude)
    thresholded[amplitude < np.max(amplitude) / 10] = 0

    # Kept as in the source: a pulse lying across the window edge gets a wrong width.
    input_duration = _calc_RMS(time, _summed_power(_fft(spectrum_amplitude))) * math.sqrt(2) * _FWHM
    guess_chirp0 = Gaussian(input_duration, Omega, spectrum_amplitude, 1)[0].item()
    guess_desired_chirp = Gaussian(duration, Omega, spectrum_amplitude, chirp_sign)[0].item()

    def find_dechirp(C):
        return _find_fwhm(C, time, 0, Omega, omega0, thresholded)

    dechirp_pos, diff_pos = _fminsearch(find_dechirp, guess_chirp0, 1e-20)
    dechirp_neg, diff_neg = _fminsearch(find_dechirp, -guess_chirp0, 1e-20)
    dechirp = dechirp_pos if diff_pos < diff_neg else dechirp_neg

    sign = np.sign(np.asarray(chirp_sign).item())

    def find_optimal_chirp(C):
        return _find_fwhm(abs(C) * sign + dechirp, time, duration, Omega, omega0, thresholded)

    stretching_chirp, _ = _fminsearch(find_optimal_chirp, guess_desired_chirp, 1e-20)
    chirp = abs(stretching_chirp) * sign + dechirp
    return np.full((1, 1), chirp), _chirped(spectrum_amplitude, chirp, Omega, omega0)


def calc_chirp():
    """Return Cornell's ordered Gaussian/General container."""
    return {"Gaussian": Gaussian, "General": General}


__all__ = ["calc_chirp"]
