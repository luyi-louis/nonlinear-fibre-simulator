"""Literal NumPy ports of Cornell's fixed-distance pulse stretchers."""

from __future__ import annotations

import math

import numpy as np

from . import _grating_optics as optics
from . import _octave_rounding as o
from ._octave_elementwise import stored


def _round(value):
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def _recentre(field, field_w):
    """Shift the stretched pulse back, by its peak and then by its first moment."""
    def strong(values):
        magnitude = o.magnitude(values)
        return np.where(magnitude < np.max(magnitude) / 3, 0, values)

    def moment(values):
        index, power = np.arange(1.0, values.size + 1), o.power(values)
        return optics.trapz(index, index * power) / optics.trapz(index, power)

    field0 = strong(optics.to_time(field_w))
    field = np.roll(field, int(np.argmax(o.power(field0))) - int(np.argmax(o.power(field))))
    return np.roll(field, -_round(moment(strong(field)) - moment(field0)))


def _stretch(field_w, phase):
    return _recentre(optics.to_time(o.product(field_w, o.phasor(phase))), field_w)


def _considered(stretched, complex_angle, wavelength):
    magnitude = o.magnitude(optics.to_spectrum(stretched))
    return (magnitude > np.max(magnitude) / 1e2) & ~complex_angle & (wavelength > 0)


def _extent(values, considered):
    return np.max(values[considered]) - np.min(values[considered])


def _array(value):
    return np.array(value).reshape(1, -1)


def _finish(stretched, offset, time, phase):
    """Return the field on its input frequencies and the recovery factors."""
    ramp = 2 * np.pi * offset * time
    return (stored(o.product(stretched, np.conj(o.phasor(ramp))))[:, None],
            [stored(o.phasor(ramp))[:, None], stored(np.conj(o.phasor(phase)))[:, None]])


def _missing_positions(considered):
    # Kept as in the source: the unused branch leaves an empty array, then indexes it.
    last = int(np.flatnonzero(considered)[-1]) + 1
    raise IndexError(f"index ({last}): out of bound 0")


def _single_offner(offcenter, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, R, m):
    unused = np.zeros(wavelength.size)
    if offcenter > 0 and offcenter < R:
        rejected = complex_angle | (wavelength < 0)
        optics.reject(rejected)
        original, field_w = field_w, np.where(rejected, 0, field_w)
        if optics.energy_kept(original, field_w):
            phase, *positions = optics.offner_phase(
                0, offcenter, theta_in, np.where(rejected, 0, theta_out), wavelength, spacing, R, m)
            phase = optics.round_trip(phase, ~rejected)
            return _stretch(field_w, phase), phase, positions
    return optics.to_time(field_w), unused, [unused] * 4


def _double_offner(separation, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, R, m):
    if separation > 0 and separation < 2 * R:
        rejected = complex_angle | (wavelength < 0)
        optics.reject(rejected)
        original, field_w = field_w, np.where(rejected, 0, field_w)
        if optics.energy_kept(original, field_w):
            phase = optics.aberration_free_phase(
                separation, theta_in, np.where(rejected, 0, theta_out), wavelength, spacing, m)
            phase = optics.round_trip(phase, ~rejected)
            return _stretch(field_w, phase), phase
    return optics.to_time(field_w), np.zeros(wavelength.size)


def pulse_stretcher_addNormalDispersion_single(
    stretcher_type, offcenter_l, theta_in, wavelength0, time, field, grating_spacing, R_or_f,
    verbose=False, m=-1,
):
    """Stretch a pulse with normal dispersion at one fixed distance.

    Return field, grating size, roof-mirror size, two optics sizes and the
    two factors that recover the unstretched field.
    """
    if stretcher_type not in ("single-Offner", "double-Offner", "Martinez"):
        raise ValueError("The value of stretcher_type is wrong.")
    distance, theta_in, wavelength0, spacing, R, m = map(
        optics.scalar, (offcenter_l, theta_in, wavelength0, grating_spacing, R_or_f, m))
    if distance < 0:
        raise ValueError("The offcenter/l input variable must be non-negative.")
    time, field = optics.pulse_columns(time, field)
    field_w, wavelength, _, offset = optics.centre_spectrum(time, field, wavelength0)
    theta_out, complex_angle = optics.diffraction_angles(m * wavelength / (spacing * 1e9) + o.sin(theta_in))

    lens1 = lens2 = grating = None
    if stretcher_type == "single-Offner":
        stretched, phase, positions = _single_offner(
            distance, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, R, m)
    elif stretcher_type == "double-Offner":
        stretched, phase = _double_offner(
            distance, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, R, m)
    elif distance > 0 and distance < R:
        field_w, phase, lens1, lens2, grating = optics.martinez(
            distance, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, R, m)
        stretched = _stretch(field_w, phase)
    else:
        stretched, phase = optics.to_time(field_w), np.zeros(time.size)
    if optics.scalar(verbose):
        raise NotImplementedError("MATLAB-compatible findpeaks and the Cornell figure are outside this port")

    considered = _considered(stretched, complex_angle, wavelength)
    if stretcher_type == "single-Offner":
        y, leftmost, rightmost, convex = (values[considered] for values in positions)
        size1 = [_array([np.min(edge), np.max(edge)]) for edge in (leftmost, rightmost)]
        size2 = _array(np.max(convex) - np.min(convex))
        grating_size = _array([np.min(y), np.max(y)])
        roof_mirror_size = _array(abs(grating_size[0, 1] - grating_size[0, 0]) * o.cos(theta_in))
    else:
        if stretcher_type == "double-Offner":
            extent = _extent(distance * o.tan(theta_out), considered)
            size1 = _array(_extent(2 * R * theta_out, considered))
            size2 = size1 / 2
        else:
            if grating is None:
                _missing_positions(considered)
            size1, size2 = (_array(_extent(values, considered)) for values in (lens1, lens2))
            extent = _extent(grating, considered)
        grating_size, roof_mirror_size = _array(extent), _array(extent * o.cos(theta_in))

    stretched_field, recover_info = _finish(stretched, offset, time, phase)
    return stretched_field, grating_size, roof_mirror_size, size1, size2, recover_info


def pulse_stretcher_addAnomalousDispersion_single(
    stretcher_type, separation_l, theta_in, wavelength0, time, field, grating_spacing, *varargin,
):
    """Stretch a pulse with anomalous dispersion at one fixed distance.

    Optional arguments are ``verbose, m``, after ``focal_length`` for a
    Martinez stretcher. A Martinez call without ``verbose`` fails, as in the
    source, where the focal length is then read as ``verbose``.
    """
    if stretcher_type not in ("Treacy-r", "Treacy-t", "Martinez"):
        raise ValueError("The value of stretcher_type is wrong.")
    distance, theta_in, wavelength0, spacing = map(
        optics.scalar, (separation_l, theta_in, wavelength0, grating_spacing))
    if distance < 0:
        raise ValueError("The separation/l input variable must be non-negative.")
    focal_length = 0
    if stretcher_type == "Martinez":
        if not varargin:
            raise ValueError('Martinez stretcher needs an extra "focal length" input argument.')
        focal_length = optics.scalar(varargin[0])
        if len(varargin) > 1:  # kept as in the source: a lone focal length stays in place
            varargin = varargin[1:]
    verbose, m = (optics.scalar(value) for value in (*varargin, *(False, -1)[len(varargin):]))

    time, field = optics.pulse_columns(time, field)
    field_w, wavelength, center, offset = optics.centre_spectrum(time, field, wavelength0)
    theta_out, complex_angle = optics.diffraction_angles(m * wavelength / (spacing * 1e9) + o.sin(theta_in))

    cosine_squared = 1 - (-m * (center * 1e-9) / spacing - o.sin(theta_in)) ** 2
    added_GDD = (distance - focal_length) * 2 * (
        m**2 * center**3 / (2 * np.pi * optics.LIGHT_SPEED**2 * spacing**2)
        * np.emath.power(cosine_squared, -1.5) * 1e-3)

    phase, positions = np.zeros(time.size), None
    if stretcher_type == "Martinez":
        if distance > focal_length:
            field_w, phase, *positions = optics.martinez(
                distance, theta_in, theta_out, complex_angle, wavelength, field_w, spacing, focal_length, m)
    elif distance > 0:
        rejected = complex_angle | (wavelength < 0)
        weak = o.magnitude(field_w) < np.max(o.magnitude(field_w)) / 1e3
        optics.reject(rejected | weak)
        field_w = np.where(rejected | weak, 0, field_w)
        angles = np.where(rejected, 0, theta_out)
        phase = optics.round_trip(
            optics.treacy_phase(stretcher_type, distance, theta_in, angles, wavelength, spacing, m), ~rejected)
        positions = [distance * o.tan(-angles)]
    stretched = optics.to_time(field_w) if positions is None else _stretch(field_w, phase)

    considered = _considered(stretched, complex_angle, wavelength)
    if positions is None:
        _missing_positions(considered)
    *lenses, extent = (_extent(values, considered) for values in positions)
    if verbose:
        raise NameError("'optimal_value' undefined")  # kept as in the source

    stretched_field, recover_info = _finish(stretched, offset, time, phase)
    return (stretched_field, _array(added_GDD), _array(extent), _array(extent * o.cos(theta_in)),
            *map(_array, lenses), recover_info)


__all__ = ["pulse_stretcher_addAnomalousDispersion_single", "pulse_stretcher_addNormalDispersion_single"]
