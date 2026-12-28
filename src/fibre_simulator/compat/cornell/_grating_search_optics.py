"""Geometry and starting point of Cornell's searching compressors and stretchers.

Same lines as in the fixed-distance versions (contract
docs/contracts/cornell-pulse-compressor-search.md), evaluated in the order and
with the rounding of Octave, because a search follows the last bit.
Private: arrays are one-dimensional; distances in metres, wavelengths in
nanometres, time in picoseconds.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import linalg

from . import _octave_rounding as o
from .chirp import _fminsearch


LIGHT_SPEED = 299792.458  # nm/ps
ALL_REJECTED = "All the spectral components are rejected with the selected diffractive order."
FINDPEAKS_MISSING = (
    "MATLAB's findpeaks is unavailable: give findpeaks, a function that measures the widths")
TWO_PI = 2 * np.pi


def scalar(value):
    return np.asarray(value).item()


def refuse_undefined(numbers, angles=(), not_zero=()):
    """The source goes on among NaN and infinities, down to meaningless distances; this port stops."""
    if (any(math.isnan(value) for value in numbers) or not all(map(math.isfinite, angles))
            or any(value == 0 for value in not_zero)):
        raise NotImplementedError("an undefined number, or a zero spacing or wavelength, is outside this port")


def divided(left, right):
    """Division of two real numbers that gives infinity or NaN rather than an error."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(left) / np.float64(right))


def cell(value):
    """Store one number or one row as Octave does; an empty size keeps its shape."""
    value = np.array(value, dtype=float)
    return value.reshape(1, -1) if value.size else value


def pulse_columns(time, field):
    time, field = np.asarray(time), np.asarray(field)
    if field.shape != (time.size, 1) or time.ndim > 2 or max(time.shape, default=0) != time.size:
        raise ValueError("field must be one column with as many points as time")
    if time.dtype != np.float64 or field.dtype not in (np.dtype("float64"), np.dtype("complex128")):
        raise TypeError("time and field must be in double precision")
    return time.reshape(-1), field[:, 0]


class Pulse:
    """Pulse moved to its spectral centre, with the wavelengths of its spectrum."""

    def __init__(self, transforms, time, field, wavelength0, half_integer_grid):
        time, field = pulse_columns(time, field)
        N, dt, c = time.size, abs(time[1] - time[0]), LIGHT_SPEED
        index = np.arange(N) - (N / 2 if half_integer_grid else N // 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            wavelength = c / (index / N / dt + c / wavelength0)
            field_w = np.fft.fftshift(transforms.ifft(field))
            f = c / wavelength
            f_c = _center_frequency(f, o.power(field_w))
            if not math.isfinite(f_c):
                raise NotImplementedError("a zero or non-finite field has no spectral centre")
            self.wavelength_c = float(c / f_c)
            self.wavelength = c / (f + f_c - c / wavelength0)
            self.f, self.f_c, self.offset = f, f_c, f_c - c / wavelength0
            self.time, self.transforms = time, transforms
            self.ramp = o.phasor(TWO_PI * self.offset * time)
            self.field = o.narrowed(o.product(field, self.ramp))
            self.field_w = np.fft.fftshift(transforms.ifft(self.field))
            self.frequency = c / self.wavelength

    def recovered(self, field, phase):
        """Return the field on its input frequencies and the two recovery factors."""
        return (o.narrowed(o.product(field, np.conj(self.ramp)))[:, None],
                [o.narrowed(self.ramp)[:, None], o.narrowed(np.conj(o.phasor(phase)))[:, None]])


def _center_frequency(f, spectrum):
    positive = f > 0
    f, spectrum = f[positive], spectrum[positive]
    spectrum = np.where(spectrum < np.max(spectrum) / 10, 0, spectrum)
    area = o.trapz(f, spectrum)
    return o.trapz(f, f * spectrum) / area


def rms(x, y):
    """Return the RMS width of ``y`` and its first moment; the width may be complex."""
    area = o.trapz(x, y)
    first = o.trapz(x, x * y) / area
    second = o.trapz(x, x * x * y) / area
    variance = second - math.pow(first, 2)
    return (math.sqrt(variance) if not variance < 0 else complex(0, math.sqrt(-variance))), first


def centred(pulse, field_w, phase=None):
    """Return to time and bring the peak to the middle of the window."""
    if phase is not None:
        field_w = o.product(field_w, o.phasor(phase))
    field = pulse.transforms.fft(np.fft.ifftshift(field_w))
    return np.roll(field, field.size // 2 - int(np.argmax(o.power(field))))


def reject(rejected):
    if np.all(rejected):
        raise ValueError(ALL_REJECTED)


def round_trip(phase, accepted):
    """Phase of both passes, modulo ``2*pi`` as Octave computes it."""
    result = np.zeros(phase.size)
    x = 2 * phase[accepted]
    quotient = x / TWO_PI
    nearest = np.floor(quotient + 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        whole = (nearest != 0) & (np.abs((quotient - nearest) / nearest) < np.finfo(float).eps)
    result[accepted] = np.where(whole, 0.0, np.abs(x - TWO_PI * np.floor(quotient)))
    return result


def weak(field_w):
    amplitude = o.magnitude(field_w)
    return amplitude < np.max(amplitude) / 1e3


def energy_kept(before, after):
    return abs(o.total(o.power(after)) / o.total(o.power(before)) - 1) < 0.05


def diffracted(wavelength, spacing, theta_in, m):
    """Sine of the diffracted angle."""
    return m * wavelength / (spacing * 1e9) + math.sin(theta_in)


def grating_curvature(m, wavelength_c, spacing, theta_in, factor):
    """Dispersion of a grating pair per metre (fs^2/m); None beyond the cut-off."""
    cosine_squared = 1 - math.pow(-m * (wavelength_c * 1e-9) / spacing - math.sin(theta_in), 2)
    if cosine_squared < 0:
        return None
    power = math.pow(cosine_squared, -1.5) if cosine_squared else math.inf
    return (math.pow(m, 2) * math.pow(wavelength_c, 3)
            / (factor * math.pow(LIGHT_SPEED, 2) * math.pow(spacing, 2)) * power * 1e-3)


def refuse_complex_start(propagate, distance):
    """The centre of the spectrum is beyond the cut-off: the source starts from a complex distance.

    Its geometry then rejects the pulse at the first evaluation, or the search
    goes on among complex distances, which this port refuses.
    """
    def evaluate(value):
        propagate(value)
        raise NotImplementedError("the centre of the spectrum is not diffracted: complex starting distance")

    _fminsearch(evaluate, distance, 1e-10)


def treacy(pulse, kind, separation, theta_in, theta_out, spacing, m, finish=centred):
    """Return field, positions on the second grating and added phase."""
    wavelength, field_w = pulse.wavelength, pulse.field_w
    if not separation > 0:
        still = np.zeros(theta_out.size)
        return centred(pulse, field_w), still, still
    outside = (theta_out.imag != 0) | (wavelength < 0)
    rejected = outside | weak(field_w)
    reject(rejected)
    field_w = np.where(rejected, 0, field_w)
    if kind == "Treacy-beta2":
        with np.errstate(divide="ignore"):
            omega = TWO_PI * LIGHT_SPEED / wavelength
        center = pulse.wavelength_c
        phi2 = (-math.pow(m, 2) * math.pow(center, 3) * (separation * 1e9)
                / (TWO_PI * math.pow(LIGHT_SPEED, 2) * math.pow(spacing * 1e9, 2))
                * math.pow(1 - math.pow(-m * center / (spacing * 1e9) - math.sin(theta_in), 2), -1.5))
        shifted = omega - omega[omega.size // 2]
        phase = phi2 / 2 * (shifted * shifted) * 2
        return centred(pulse, field_w, phase), None, phase
    theta_out = np.where(outside, 0, theta_out.real)
    tangent = o.tan(-theta_out)
    grating_phase = m * 2 * np.pi * separation * tangent / spacing
    if kind == "Treacy-r":
        geometry = 1 + o.cos(theta_in + theta_out)
        grating_phase = np.pi + grating_phase
    else:
        geometry = 1 - o.cos(theta_in - theta_out)
    distance = (separation * 1e9) * o.sec(theta_out) * geometry
    phase = round_trip(TWO_PI / wavelength * distance + grating_phase, ~outside)
    return finish(pulse, field_w, phase), separation * tangent, phase


def offner_with_aberration(pulse, separation, offcenter, theta_in, theta_out, spacing, R, m):
    """Return field, grating, two concave and convex positions, and added phase."""
    wavelength, field_w = pulse.wavelength, pulse.field_w
    if not (offcenter > -R and offcenter < R):
        still = np.zeros(theta_out.size)
        return centred(pulse, field_w), still, still, still, still, still
    outside = (theta_out.imag != 0) | (wavelength < 0)
    rejected = outside | weak(field_w)
    reject(rejected)
    field_w = np.where(rejected, 0, field_w)
    phase, positions = offner_phase(
        separation, offcenter, theta_in, np.where(outside, 0, theta_out.real), wavelength, spacing, R, m)
    phase = round_trip(phase, ~outside)
    return (centred(pulse, field_w, phase), *positions, phase)


def offner_phase(separation, offcenter, theta_in, theta_out, wavelength, spacing, R, m):
    theta_diff = theta_in - theta_out
    cosine = o.cos(theta_diff)
    theta = o.asin(-offcenter / 2 / R * cosine)
    psi = o.asin(-offcenter / R * cosine)
    delta = psi - 2 * theta

    l1 = 2 * R * (o.cos(theta) + o.tan(theta_diff) * o.sin(theta))
    l2 = R * (2 * o.cos(theta) - o.cos(psi))
    tmp = 2 * (l2 * o.sin(psi) - l1 * o.sin(delta))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = tmp / (o.cos(delta) * o.cot(delta - theta_out) - o.sin(delta))
        y = tmp / (o.cos(delta - theta_out) - o.tan(delta) * o.sin(delta - theta_out))
        tmp2 = 2 * (delta + theta_diff - np.pi / 2)
        theta1 = 2 * theta_in - theta_out - np.pi / 2 - tmp2
        delta_l = separation * o.csc(theta1) * o.cos(theta_diff - tmp2)
        distance = 2 * (l1 + l2) - x - y * math.sin(theta_in) + delta_l
        phase = TWO_PI / wavelength * distance * 1e9 + -m * 2 * np.pi * y / spacing

    phi = theta_diff - np.pi / 2 - theta
    convex = R * (psi - theta + phi)
    return phase, (y, 2 * R * phi, 2 * R * ((psi - theta) * 2 + phi), convex)


def offner_without_aberration(pulse, separation, theta_in, theta_out, spacing, R, m, two_sided, finish):
    """Return the field given by ``finish`` and the added phase."""
    wavelength, field_w = pulse.wavelength, pulse.field_w
    if separation > (-2 * R if two_sided else 0) and separation < 2 * R:
        rejected = (theta_out.imag != 0) | (wavelength < 0)
        reject(rejected)
        original, field_w = field_w, np.where(rejected, 0, field_w)
        if energy_kept(original, field_w):
            theta_out = np.where(rejected, 0, theta_out.real)
            x = separation * o.sec(-theta_out)
            phi = -theta_out - (np.pi / 2 - theta_in)
            distance = -x * (1 + o.sin(phi))
            grating_phase = -m * 2 * np.pi * (separation * o.tan(-theta_out)) / spacing
            phase = round_trip(TWO_PI / wavelength * distance * 1e9 + grating_phase, ~rejected)
            return finish(pulse, field_w, phase), phase
    return finish(pulse, field_w), np.zeros(theta_out.size)


def _lens(height, theta_in, f):
    radius = (1.45 - 1) * f
    return (theta_in - o.atan(height / f), np.abs(height) > radius * 0.8,
            f - np.sqrt(height * height + math.pow(f, 2)))


def martinez(pulse, distance, theta_in, theta_out, spacing, f, m, finish):
    """Return field, heights on both lenses, positions on the grating and added phase."""
    wavelength, field_w = pulse.wavelength, pulse.field_w
    rejected = (theta_out.imag != 0) | (np.abs(theta_out.real) > np.pi / 2 * 0.9) | (wavelength < 0)
    reject(rejected)
    original, field_w = field_w, np.where(rejected, 0, field_w)
    if not energy_kept(original, field_w):
        raise ValueError(ALL_REJECTED)
    theta_out = np.where(rejected, 0, theta_out.real)
    spectrum = o.power(field_w)
    phi = o.total(theta_out * spectrum) / o.total(spectrum) - theta_out

    h_lens1 = distance * o.tan(phi)
    theta_lens1, beyond_lens, lens1_path = _lens(h_lens1, phi, f)
    rejected = rejected | beyond_lens
    h_lens2 = h_lens1 + 2 * f * o.tan(theta_lens1)
    theta_lens2, _, lens2_path = _lens(h_lens2, theta_lens1, f)
    phi2 = -theta_lens2

    with np.errstate(invalid="ignore"):
        ll1, ll2 = h_lens2 * o.cot(phi2), h_lens2 * o.csc(phi2)
    ll1[np.isnan(ll1)] = 2 * f - distance
    ll2[np.isnan(ll2)] = 2 * f - distance
    slanted = (ll1 - distance) / o.cos(theta_out)
    x, y = slanted * o.cos(theta_out + phi2), slanted * o.sin(phi2)
    path = (distance * o.sec(phi) + 2 * f * o.sec(theta_lens1) + ll2 - x
            - y * math.sin(theta_in) + lens1_path + lens2_path)
    phase = round_trip(TWO_PI / wavelength * path * 1e9 + -m * 2 * np.pi * y / spacing, ~rejected)
    return finish(pulse, field_w, phase), h_lens1, h_lens2, y, phase


def _fit(x, y, degree):
    """Coefficients of Octave's centred ``polyfit`` and its two scaling numbers."""
    count = x.size
    mean = o.total(x) / count
    deviation = math.sqrt(o.total((x - mean) * (x - mean)) / (count - 1)) if count > 1 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        x = (x - mean) / deviation
    columns = [np.ones(count)]
    for _ in range(degree):
        columns.append(columns[-1] * x)
    unused = 0
    if degree >= count:
        warnings.warn(
            "polyfit: degree of polynomial N is >= number of data points; solution is not unique",
            RuntimeWarning)
        unused = degree + 1 - count
    v = np.asfortranarray(np.column_stack(columns[::-1])[:, unused:])
    q, r, pivot = linalg.qr(v, mode="economic", pivoting=True)
    coefficients = np.zeros(degree + 1)
    # Column-major, as Octave: SciPy's solver would otherwise solve the transposed system.
    coefficients[unused + pivot] = linalg.lapack.dtrtrs(np.asfortranarray(r), q.T @ y)[0]
    return coefficients, mean, deviation


def _unwrapped(phase):
    if phase.size == 1:
        return phase
    difference = np.concatenate((phase[:1], phase[:-1])) - phase
    turns = np.floor(np.abs(difference) / TWO_PI + 0.5) * TWO_PI
    return phase + np.cumsum(
        turns * ((difference > np.pi).astype(float) - (difference < -np.pi).astype(float)))


def spectral_curvature(pulse):
    """``characterize_spectral_phase(f, field, 3)``: its first output only (fs^2)."""
    f, field, transforms = pulse.frequency, pulse.field, pulse.transforms
    N, half = field.size, field.size // 2
    if N < 4:  # the source interpolates an instantaneous frequency that this port does not return
        raise ValueError("interp1: minimum of 2 points required in each dimension")
    index, spectrum = np.arange(1.0, N + 1), o.power(field)
    center = o.total(index * spectrum) / o.total(spectrum)
    if abs(int(np.argmax(spectrum)) + 1 - center) > N / 4:
        spectrum = np.fft.fftshift(spectrum)
        center = o.total(index * spectrum) / o.total(spectrum)
        center = center - half if center >= half + 1 else center + half
    phase_shift = np.fft.ifftshift(TWO_PI * index / N * center)
    field_w = np.fft.fftshift(o.product(transforms.ifft(field), np.conj(o.phasor(phase_shift))))

    spectrum = o.power(field_w)
    spectrum = np.where(spectrum < np.max(spectrum) / 20, 0, spectrum)
    bandwidth, center_f = rms(f, spectrum)
    if isinstance(bandwidth, complex) or not math.isfinite(bandwidth):
        raise NotImplementedError("the spectral width of this field is not a real number")
    center_index = int(np.argmin(np.abs(f - center_f))) + 1
    points = math.ceil(bandwidth * 2 / ((f[-1] - f[0]) / (N - 1)))
    span = math.ceil(points * 1.5)
    selected = slice(max(1, center_index - span) - 1, min(N, center_index + span))
    omega = TWO_PI * f[selected]
    middle, reach = math.ceil(omega.size / 2), math.floor(points * 0.7)
    region = slice(max(1, middle - reach) - 1, min(omega.size, middle + reach))

    phase = _unwrapped(o.angle(field_w[selected]))
    p, mean, deviation = _fit(omega[region], phase[region], 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        phase = phase - (p[1] * ((omega - mean) / deviation) + p[2])
    p, _, deviation = _fit(omega[region], phase[region], 3)
    return float(p[1] / math.pow(deviation, 2) * 2 * 1e6) if deviation else math.nan


def first_width(findpeaks, field, time):
    """First width that ``findpeaks`` measures at half height, in picoseconds; None without a peak."""
    if findpeaks is None:
        raise NotImplementedError(FINDPEAKS_MISSING)
    intensity = o.power(field)
    threshold = np.max(intensity) / 1.0001
    widths = np.asarray(findpeaks(
        intensity[:, None], time[:, None], MinPeakHeight=float(threshold),
        WidthReference="halfheight", MinPeakProminence=float(threshold / 2)))
    return float(widths.reshape(-1, order="F")[0]) if widths.size else None


def width(findpeaks, field, time):
    value = first_width(findpeaks, field, time)
    if value is None:
        raise IndexError("index (1): out of bound; value 1 out of bound 0")
    return value


def edges(values, considered):
    """Lowest and highest positions on an optic; empty as for ``extent``."""
    if not np.any(considered):
        return np.zeros((0, 2))
    return np.array([np.min(values[considered]), np.max(values[considered])])


def extent(values, considered):
    """Size of an optic; empty, as in the source, when no strong component is diffracted."""
    if not np.any(considered):
        return np.zeros((0, 1))
    return np.max(values[considered]) - np.min(values[considered])


__all__ = []
