"""Literal port of Cornell pulse_compressor_single, with the rounding of GNU Octave."""

from __future__ import annotations

import numpy as np

from . import _grating_optics as optics
from . import _octave_rounding as o
from .materials import Sellmeier_coefficients


_REQUIRED = {
    "Treacy-r": 1, "Treacy-t": 1, "Treacy-beta2": 1, "prism": 2, "grism1": 3, "grism2": 3,
    "Offner1": 2, "Offner3": 2, "Offner2": 3, "Martinez": 2,
}


def _index(material, wavelength):
    """Refractive index at wavelengths in nanometres; complex inside a resonance."""
    a, b = Sellmeier_coefficients(material)
    squared = (np.asarray(wavelength, dtype=float).reshape(-1, 1) / 1e3) ** 2
    with np.errstate(invalid="ignore"):
        return o.square_root(1 + np.cumsum(a * squared / (squared - b * b), axis=1)[:, -1])


def _keep(values, accepted):
    """Set rejected angles to zero; the remaining ones are real."""
    return np.where(accepted, values, 0).real


def _weak(field_w):
    amplitude = o.magnitude(field_w)
    return amplitude < np.max(amplitude) / 1e3


def _treacy(kind, separation, theta_in, wavelength, center, field_w, spacing, m):
    if not separation > 0:
        return field_w, None
    theta_out, complex_angle = optics.diffraction_angles(
        m * (center if kind == "Treacy-beta2" else wavelength) / (spacing * 1e9) + o.sin(theta_in))
    rejected = complex_angle | (wavelength < 0)
    optics.reject(rejected | _weak(field_w))
    field_w = np.where(rejected | _weak(field_w), 0, field_w)
    if kind == "Treacy-beta2":
        omega = 2 * np.pi * optics.LIGHT_SPEED / wavelength
        phi2 = -m**2 * center**3 * (separation * 1e9) / (
            2 * np.pi * optics.LIGHT_SPEED**2 * (spacing * 1e9) ** 2) * (
            1 - (-m * center / (spacing * 1e9) - o.sin(theta_in)) ** 2) ** (-1.5)
        return field_w, (phi2 / 2 * (omega - omega[omega.size // 2]) ** 2) * 2
    phase = optics.treacy_phase(
        kind, separation, theta_in, np.where(rejected, 0, theta_out), wavelength, spacing, m)
    return field_w, optics.round_trip(phase, ~rejected)


def _prism(separation, wavelength, center, field_w, alpha, material):
    n = _index(material, wavelength)
    theta_in = o.asin(_index(material, center)[0] * o.sin(alpha / 2))
    theta2 = o.asin(o.quotient(o.sin(theta_in), n))
    theta3 = alpha - theta2
    theta4 = o.asin(o.product(n, o.sin(theta3)))
    if not separation > 0:
        return field_w, None

    power = o.power(field_w)
    considered = (power > np.max(power) / 1e4) & (theta4.imag == 0) & (wavelength > 0)
    rejected = (theta4.imag != 0) | (wavelength < 0)
    optics.reject(rejected | _weak(field_w))
    max_theta4 = np.max(theta4[considered].real)
    field_w = np.where(rejected | _weak(field_w), 0, field_w)
    theta2, theta4 = _keep(theta2, ~rejected), _keep(theta4, ~rejected)

    dh = separation * (o.tan(theta4) * o.cos(alpha / 2) - o.sin(alpha / 2))
    max_dh = separation * (o.tan(max_theta4) * o.cos(alpha / 2) - o.sin(alpha / 2))
    y = max_dh - dh
    ls = separation * (1 / o.cos(theta4))
    lp = 2 * y * o.sin(alpha / 2) / o.cos(theta2)
    lM = -y * (o.cos(alpha) + o.sin(alpha) * o.tan(theta2)) / o.cos(alpha / 2) * o.sin(theta_in)
    phase = 2 * np.pi / wavelength * ((ls + lp * _keep(n, ~rejected) + lM) * 1e9)
    total_phase = optics.round_trip(phase, ~rejected)
    total_phase[y < 0] = 0  # these rays pass over the apex of the second prism
    return field_w, total_phase


def _grism(kind, separation, theta_in, wavelength, center, field_w, spacing, alpha, material, m):
    n = _index(material, wavelength)
    diffracted = m * wavelength * 1e-9 / spacing + o.sin(theta_in)
    if kind == "grism1":
        theta2 = o.asin(o.quotient(diffracted, n))
        theta3 = alpha + theta2
        theta4 = last = o.asin(o.product(n, o.sin(theta3)))
    else:
        theta2_c = o.asin(m * center * 1e-9 / spacing + o.sin(theta_in))
        theta3_c = o.asin(_index(material, center)[0] * o.sin(alpha / 2))
        beta = theta2_c + theta3_c - alpha / 2
        theta2 = o.asin(diffracted)
        theta3 = alpha / 2 + beta - theta2
        theta4 = o.asin(o.quotient(o.sin(theta3), n))
        theta5 = alpha - theta4
        last = o.asin(o.product(n, o.sin(theta5)))
    if not separation > 0:
        return field_w, None

    power = o.power(field_w)
    considered = (power > np.max(power) / 1e4) & (last.imag == 0) & (wavelength > 0)
    optics.reject(~considered)
    max_theta = np.max(last[considered].real)
    field_w = np.where(considered, field_w, 0)
    n, theta2, theta3, theta4, last = (_keep(value, considered) for value in (n, theta2, theta3, theta4, last))
    if kind == "grism1":
        dh = separation * (o.tan(theta4) * o.cos(alpha) - o.sin(alpha))
        xdh = separation * (o.tan(max_theta) * o.cos(alpha) - o.sin(alpha)) - dh
        on_grating = xdh * (1 / o.cos(alpha)) * o.cos(theta3) / o.cos(theta2)
        ls = separation * (1 / o.cos(theta4))
        lp = xdh / o.cos(theta2) * o.tan(alpha)
        lM = xdh * (o.cos(alpha) - o.sin(alpha) * o.tan(theta2)) * (1 / o.cos(alpha)) * o.sin(theta_in)
        distance = (ls + lp * n + lM) * 1e9
    else:
        beta, theta5 = np.real(beta), _keep(theta5, considered)
        dh = separation * (o.tan(last) * o.cos(alpha / 2) - o.sin(alpha / 2))
        xdh = separation * (o.tan(max_theta) * o.cos(alpha / 2) - o.sin(alpha / 2)) - dh
        y1 = xdh * (1 / o.cos(alpha / 2))
        y2 = y1 * o.cos(theta5) / o.cos(theta4)
        y3 = np.max(y2[considered])
        on_grating = (y3 - y2) / o.cos(theta2) * o.cos(theta3)
        ls = separation * (1 / o.cos(last))
        lp = y1 * o.sin(alpha) / o.cos(theta4)
        lpg = (y3 - y2) / o.cos(theta2) * o.sin(alpha / 2 + beta)
        distance = (ls + lp * n + lpg + -on_grating * o.sin(theta_in)) * 1e9
    phase = 2 * np.pi / wavelength * distance + m * 2 * np.pi * on_grating / spacing
    total_phase = np.where(considered, 2 * phase, 0)
    total_phase[xdh < 0] = 0  # these rays pass over the apex of the second prism
    return field_w, total_phase


def _offner(separation, offcenter, theta_in, wavelength, field_w, spacing, R, m):
    if not (offcenter > -R and offcenter < R):
        return field_w, None
    theta_out, complex_angle = optics.diffraction_angles(m * wavelength / (spacing * 1e9) + o.sin(theta_in))
    rejected = complex_angle | (wavelength < 0)
    optics.reject(rejected | _weak(field_w))
    field_w = np.where(rejected | _weak(field_w), 0, field_w)
    phase = optics.offner_phase(
        separation, offcenter, theta_in, np.where(rejected, 0, theta_out), wavelength, spacing, R, m)[0]
    return field_w, optics.round_trip(phase, ~rejected)


def _aberration_free_offner(separation, theta_in, wavelength, field_w, spacing, R, m):
    if not (separation > -2 * R and separation < 2 * R):
        return field_w, None
    theta_out, complex_angle = optics.diffraction_angles(m * wavelength / (spacing * 1e9) + o.sin(theta_in))
    rejected = complex_angle | (wavelength < 0)
    optics.reject(rejected)
    original, field_w = field_w, np.where(rejected, 0, field_w)
    if not optics.energy_kept(original, field_w):
        return field_w, None
    phase = optics.aberration_free_phase(
        separation, theta_in, np.where(rejected, 0, theta_out), wavelength, spacing, m)
    return field_w, optics.round_trip(phase, ~rejected)


def pulse_compressor_single(compressor_type, separation, theta_in, wavelength0, time, field, *arguments):
    """Return the field after one compressor of fixed separation.

    ``arguments`` follow the source: grating spacing (m), apex angle (rad) and
    material, or radius (m) and off-centre distance (m), then the optional
    diffraction order. ``theta_in`` is unused by ``prism``. ``Martinez``
    always fails, as in the source.
    """
    if compressor_type not in _REQUIRED:
        raise ValueError("The value of compressor_type is wrong.")
    required = _REQUIRED[compressor_type]
    if len(arguments) < required:
        raise IndexError(f"index ({len(arguments) + 1}): out of bound; value {len(arguments) + 1} "
                         f"out of bound {len(arguments)}")
    values = [value if isinstance(value, str) else optics.scalar(value) for value in arguments]
    values, optional = values[:required], values[required:]
    m = optional[0] if optional else -1

    separation, wavelength0 = optics.scalar(separation), optics.scalar(wavelength0)
    if compressor_type != "prism":
        theta_in = optics.scalar(theta_in)
    time, field = optics.pulse_columns(time, field)
    field_w, wavelength, center, offset = optics.centre_spectrum(time, field, wavelength0)
    if compressor_type.startswith("Treacy"):
        field_w, phase = _treacy(compressor_type, separation, theta_in, wavelength, center, field_w, *values, m)
    elif compressor_type == "prism":
        field_w, phase = _prism(separation, wavelength, center, field_w, *values)
    elif compressor_type.startswith("grism"):
        field_w, phase = _grism(
            compressor_type, separation, theta_in, wavelength, center, field_w, *values, m)
    elif compressor_type == "Offner1":
        field_w, phase = _offner(0, separation, theta_in, wavelength, field_w, *values, m)
    elif compressor_type == "Offner2":
        spacing, R, offcenter = values
        field_w, phase = _offner(separation, offcenter, theta_in, wavelength, field_w, spacing, R, m)
    elif compressor_type == "Offner3":
        field_w, phase = _aberration_free_offner(separation, theta_in, wavelength, field_w, *values, m)
    else:
        raise NameError("'m' undefined")  # kept as in the source: Martinez never receives m

    result = optics.to_time(field_w if phase is None else o.product(field_w, o.phasor(phase)))
    result = np.roll(result, time.size // 2 - int(np.argmax(o.power(result))))
    return o.product(result, np.conj(o.phasor(2 * np.pi * offset * time)))[:, None]


__all__ = ["pulse_compressor_single"]
