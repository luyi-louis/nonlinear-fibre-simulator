"""Shared geometry of the Cornell grating stretchers and compressors.

Private: arrays are one-dimensional here and lengths follow the sources
(metres for distances, nanometres for wavelengths, picoseconds for time).
Functions and transforms are those that Octave calls (``_octave_rounding``):
the high orders of the phase added by a grating pair lose half of the digits.
"""

from __future__ import annotations

import math

import numpy as np

from . import _octave_rounding as o
from . import _step_arithmetic as arithmetic


LIGHT_SPEED = 299792.458  # nm/ps
ALL_REJECTED = "All the spectral components are rejected with the selected diffractive order."


def scalar(value):
    return np.asarray(value).item()


def pulse_columns(time, field):
    time, field = np.asarray(time, dtype=float).reshape(-1), np.asarray(field)
    if field.shape not in ((time.size, 1), (time.size,)):
        raise ValueError("field must be one column with as many points as time")
    return time, field.reshape(-1)


def total(values):
    return np.cumsum(values)[-1]


def trapz(x, y):
    return 0.5 * total(np.diff(x) * (y[1:] + y[:-1]))


def octave_mod(x, y):
    """Octave mod for positive y: the quotient is rounded before subtraction."""
    quotient = x / y
    nearest = np.floor(quotient + 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        whole = (nearest != 0) & (np.abs((quotient - nearest) / nearest) < np.finfo(float).eps)
    return np.where(whole, 0.0, np.abs(x - y * np.floor(quotient)))


def to_spectrum(field):
    return np.fft.fftshift(arithmetic.ifft(field))


def to_time(spectrum):
    return arithmetic.fft(np.fft.ifftshift(spectrum))


def _center_frequency(f, power):
    f, power = f[f > 0], power[f > 0]
    power = np.where(power < np.max(power) / 10, 0, power)
    return trapz(f, f * power) / trapz(f, power)


def centre_spectrum(time, field, wavelength0):
    """Return centred spectrum, wavelengths (nm), centre (nm) and offset (THz)."""
    N = time.size
    dt = abs(time[1] - time[0])
    c = LIGHT_SPEED
    with np.errstate(divide="ignore"):
        wavelength = c / ((np.arange(N) - N / 2) / N / dt + c / wavelength0)
        frequency = c / wavelength
        center = _center_frequency(frequency, o.power(to_spectrum(field)))
        wavelength = c / (frequency + center - c / wavelength0)
    offset = center - c / wavelength0
    return to_spectrum(o.product(field, o.phasor(2 * np.pi * offset * time))), wavelength, c / center, offset


def diffraction_angles(sine):
    """Return asin(sine), zero where it is complex, and the mask of those points."""
    complex_angle = ~(np.abs(sine) <= 1)
    return o.asin(np.where(complex_angle, 0, sine)), complex_angle


def reject(rejected):
    if np.all(rejected):
        raise ValueError(ALL_REJECTED)


def round_trip(phase, accepted):
    """Return the phase of both passes, modulo 2*pi, where light is accepted."""
    result = np.zeros(phase.size)
    result[accepted] = octave_mod(2 * phase[accepted], 2 * np.pi)
    return result


def energy_kept(before, after):
    before, after = total(o.power(before)), total(o.power(after))
    return abs(after / before - 1) < 0.05


def treacy_phase(kind, separation, theta_in, theta_out, wavelength, grating_spacing, m):
    """One-pass phase of a reflective ('Treacy-r') or transmissive grating pair."""
    grating_phase = m * 2 * np.pi * separation * o.tan(-theta_out) / grating_spacing
    if kind == "Treacy-r":
        geometry = 1 + o.cos(theta_in + theta_out)
        grating_phase = np.pi + grating_phase
    else:
        geometry = 1 - o.cos(theta_in - theta_out)
    distance = (separation * 1e9) * (1 / o.cos(theta_out)) * geometry
    return 2 * np.pi / wavelength * distance + grating_phase


def offner_phase(separation, offcenter, theta_in, theta_out, wavelength, grating_spacing, R, m):
    """One-pass phase of the off-centred Offner, then its positions on the optics."""
    theta_diff = theta_in - theta_out
    theta = o.asin(-offcenter / 2 / R * o.cos(theta_diff))
    psi = o.asin(-offcenter / R * o.cos(theta_diff))
    delta = psi - 2 * theta

    l1 = 2 * R * (o.cos(theta) + o.tan(theta_diff) * o.sin(theta))
    l2 = R * (2 * o.cos(theta) - o.cos(psi))
    tmp = 2 * (l2 * o.sin(psi) - l1 * o.sin(delta))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = tmp / (o.cos(delta) * (1 / o.tan(delta - theta_out)) - o.sin(delta))
        y = tmp / (o.cos(delta - theta_out) - o.tan(delta) * o.sin(delta - theta_out))
        tmp2 = 2 * (delta + theta_diff - np.pi / 2)
        theta1 = 2 * theta_in - theta_out - np.pi / 2 - tmp2
        delta_l = separation * (1 / o.sin(theta1)) * o.cos(theta_diff - tmp2)

    distance = 2 * (l1 + l2) - x - y * o.sin(theta_in) + delta_l
    phase = 2 * np.pi / wavelength * distance * 1e9 + -m * 2 * np.pi * y / grating_spacing
    phi = theta_diff - np.pi / 2 - theta
    concave_leftmost = 2 * R * phi
    concave_rightmost = 2 * R * ((psi - theta) * 2 + phi)
    return phase, y, concave_leftmost, concave_rightmost, R * (psi - theta + phi)


def aberration_free_phase(separation, theta_in, theta_out, wavelength, grating_spacing, m):
    """One-pass phase of the Offner with its first grating on centre."""
    x = separation * (1 / o.cos(-theta_out))
    phi = -theta_out - (np.pi / 2 - theta_in)
    distance = -x * (1 + o.sin(phi))
    grating_phase = -m * 2 * np.pi * (separation * o.tan(-theta_out)) / grating_spacing
    return 2 * np.pi / wavelength * distance * 1e9 + grating_phase


def _lens(height, theta_in, f):
    """Return output angle, mask of rays beyond the lens, and its path length."""
    radius = (1.45 - 1) * f
    return theta_in - o.atan(height / f), np.abs(height) > radius * 0.8, f - np.sqrt(height * height + math.pow(f, 2))


def martinez(distance, theta_in, theta_out, complex_angle, wavelength, field_w, grating_spacing, f, m):
    """Propagate through two lenses; return filtered spectrum, phase and heights."""
    rejected = complex_angle | (np.abs(theta_out) > np.pi / 2 * 0.9) | (wavelength < 0)
    reject(rejected)
    original = field_w
    field_w = np.where(rejected, 0, field_w)
    theta_out = np.where(rejected, 0, theta_out)
    power = o.power(field_w)
    theta0 = total(theta_out * power) / total(power)
    if not energy_kept(original, field_w):
        raise ValueError(ALL_REJECTED)

    phi = theta0 - theta_out
    h_lens1 = distance * o.tan(phi)
    theta_lens1, beyond_lens, lens1_path = _lens(h_lens1, phi, f)
    rejected = rejected | beyond_lens
    h_lens2 = h_lens1 + 2 * f * o.tan(theta_lens1)
    theta_lens2, _, lens2_path = _lens(h_lens2, theta_lens1, f)
    phi2 = -theta_lens2

    with np.errstate(divide="ignore", invalid="ignore"):
        ll1 = h_lens2 * (1 / o.tan(phi2))
        ll2 = h_lens2 * (1 / o.sin(phi2))
    ll1 = np.where(np.isnan(ll1), 2 * f - distance, ll1)
    ll2 = np.where(np.isnan(ll2), 2 * f - distance, ll2)
    x = (ll1 - distance) / o.cos(theta_out) * o.cos(theta_out + phi2)
    y = (ll1 - distance) / o.cos(theta_out) * o.sin(phi2)
    path = (distance * (1 / o.cos(phi)) + 2 * f * (1 / o.cos(theta_lens1)) + ll2 - x
            - y * o.sin(theta_in) + lens1_path + lens2_path)
    phase = 2 * np.pi / wavelength * path * 1e9 + -m * 2 * np.pi * y / grating_spacing
    return field_w, round_trip(phase, ~rejected), h_lens1, h_lens2, y
