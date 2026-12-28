"""Literal ports of Cornell's stretchers that search their distance for a wanted duration.

The search is Octave 8.4.0's ``fminsearch``; nothing here is claimed equal to
MATLAB.  Contract: docs/contracts/cornell-pulse-compressor-search.md.
Every evaluation measures a duration with MATLAB's ``findpeaks``, absent here:
the caller gives it, as for ``pulse_compressor``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import _grating_search_optics as optics
from . import _octave_rounding as o


_FWHM = 2 * math.sqrt(math.log(2))
_VERBOSE = "the text and figure of the stretched pulse are outside this port: give verbose false"


def _strong(values):
    amplitude = o.magnitude(values)
    return np.where(amplitude < np.max(amplitude) / 3, 0, values)


def _round(value):
    if not math.isfinite(value):
        raise ValueError("circshift: all values of N must be integers")
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def _stretched(pulse, field_w, phase=None):
    """Return to time; a stretched pulse goes back to its peak, then to its first moment."""
    def moment(values):
        return optics.rms(np.arange(1.0, values.size + 1), o.power(values))[1]

    fft = pulse.transforms.fft
    if phase is None:
        return fft(np.fft.ifftshift(field_w))
    field = fft(np.fft.ifftshift(o.product(field_w, o.phasor(phase))))
    field0 = _strong(fft(np.fft.ifftshift(field_w)))
    field = np.roll(field, int(np.argmax(o.power(field0))) - int(np.argmax(o.power(field))))
    return np.roll(field, -_round(moment(_strong(field)) - moment(field0)))


def _single_offner(pulse, offcenter, theta_in, theta_out, spacing, R, m):
    wavelength, field_w = pulse.wavelength, pulse.field_w
    still = np.zeros(wavelength.size)
    if offcenter > 0 and offcenter < R:
        rejected = (theta_out.imag != 0) | (wavelength < 0)
        optics.reject(rejected)
        original, field_w = field_w, np.where(rejected, 0, field_w)
        if optics.energy_kept(original, field_w):
            phase, positions = optics.offner_phase(
                0, offcenter, theta_in, np.where(rejected, 0, theta_out.real), wavelength, spacing, R, m)
            phase = optics.round_trip(phase, ~rejected)
            return (_stretched(pulse, field_w, phase), *positions, phase)
    return _stretched(pulse, field_w), still, still, still, still, still


class _PeakSearch:
    """Objective for ``fminsearch`` that can be empty (None), as when a pulse has no peak.

    The source swallows the missing peak.  An empty value then loses every
    comparison of Octave's search, as NaN does here; it stops the search only
    where the search stores it: at the first two points and at a shrink.
    """

    def __init__(self, objective):
        self.objective, self.step, self.best = objective, "first", math.nan

    def __call__(self, distance):
        value = self.objective(distance)
        if value is None:
            print()
            if self.step in ("first", "second", "shrink"):
                raise ValueError("=: nonconformant arguments (op1 is 1x1, op2 is 0x1)")
            value = math.nan
        if self.step == "first":
            self.step, self.best = "second", value
        elif self.step in ("second", "expand", "shrink"):
            self.step, self.best = "reflect", min(self.best, value)
        elif value < self.best:
            self.step = "expand" if self.step == "reflect" else "reflect"
            self.best = value
        else:
            self.step = "contract" if self.step == "reflect" else "shrink"
        return value


def _start(pulse, desired_duration, spacing, theta_in, m, sign):
    """Distance that a grating pair would need, from the durations of Gaussian pulses."""
    t_fwhm = optics.rms(pulse.time, o.power(pulse.field))[0] * _FWHM
    omega_fwhm = optics.rms(pulse.f - pulse.f_c, o.power(pulse.field_w))[0] * 2 * np.pi * _FWHM
    guess = optics.divided(sign * (desired_duration - t_fwhm), omega_fwhm) * 1e6 / 2
    guess = float(np.fmin(guess, 0) if sign < 0 else np.fmax(guess, 0))
    per_metre = optics.grating_curvature(m, pulse.wavelength_c, spacing, theta_in, optics.TWO_PI)
    if per_metre is None:
        return None if guess else 0.0
    return optics.divided(guess / 2, per_metre)


def _considered(pulse, field, theta_out):
    amplitude = o.magnitude(np.fft.fftshift(pulse.transforms.ifft(field)))
    return (amplitude > np.max(amplitude) / 1e2) & (theta_out.imag == 0) & (pulse.wavelength > 0)


def _lens_sizes(positions, considered, theta_in):
    size1, size2, size = (optics.extent(values, considered) for values in positions)
    return [size, size * math.cos(theta_in), size1, size2]


def _missing_positions(considered):
    """Without propagation the source's positions are empty."""
    if np.any(considered):  # kept as in the source: they are indexed all the same
        last = int(np.flatnonzero(considered)[-1]) + 1
        raise IndexError(f"index ({last}): out of bound; value {last} out of bound 0")
    return [np.zeros(considered.size)] * 3


def pulse_stretcher_addNormalDispersion(
    stretcher_type, desired_duration, theta_in, wavelength0, time, field, grating_spacing, R_or_f,
    *varargin, findpeaks=None, rand=None,
):
    """Find the distance that stretches a pulse to ``desired_duration`` (ps).

    Optional arguments are ``verbose, global_opt, m``.
    ``rand`` is a function without argument that returns one uniform number;
    it is asked only when the first search ends more than 0.1 % away.
    ``global_opt`` changes nothing here: the source tries MATLAB's Global
    Optimization Toolbox, catches its absence and keeps the local result.

    Return distance, field, grating size, roof-mirror size, two optics sizes
    and the two factors that recover the unstretched field.
    """
    if stretcher_type not in ("single-Offner", "double-Offner", "Martinez"):
        raise ValueError("The value of stretcher_type is wrong.")
    optional = [optics.scalar(value) for value in varargin]
    verbose, _, m = (optional + [False, False, -1][len(optional):])[:3]
    desired_duration, theta_in, wavelength0, spacing, R = map(
        optics.scalar, (desired_duration, theta_in, wavelength0, grating_spacing, R_or_f))
    optics.refuse_undefined((desired_duration, wavelength0, spacing, R, m), (theta_in,), (spacing, wavelength0))

    with o.Transforms() as transforms:
        pulse = optics.Pulse(transforms, time, field, wavelength0, True)
        theta_out = o.asin(optics.diffracted(pulse.wavelength, spacing, theta_in, m))

        def stretch(distance):
            if stretcher_type == "single-Offner":
                return _single_offner(pulse, distance, theta_in, theta_out, spacing, R, m)
            if stretcher_type == "double-Offner":
                return optics.offner_without_aberration(
                    pulse, distance, theta_in, theta_out, spacing, R, m, False, _stretched)
            if distance > 0 and distance < R:
                return optics.martinez(pulse, distance, theta_in, theta_out, spacing, R, m, _stretched)
            return _stretched(pulse, pulse.field_w), np.zeros(theta_out.size)

        def distance_to_wish(distance):
            measured = optics.first_width(findpeaks, stretch(distance)[0], pulse.time)
            return None if measured is None else abs(measured - desired_duration)

        high = {"single-Offner": R * 0.9, "double-Offner": R * 2 * 0.9, "Martinez": R}[stretcher_type]
        start = _start(pulse, desired_duration, spacing, theta_in, m, -1)
        if start is None:
            optics.refuse_complex_start(stretch, high / 2)
        start = start + R if stretcher_type == "Martinez" else -start
        best, value = optics._fminsearch(_PeakSearch(distance_to_wish), start, 1e-10)
        if optics.divided(value, desired_duration) > 0.001:
            if rand is None:
                raise ValueError("the first search missed the wanted duration: give rand, which draws "
                                 "the second starting point")
            best, value = optics._fminsearch(
                _PeakSearch(distance_to_wish), float(rand()) * (high - 0) + 0, 1e-10)
        best = 0 if best < 0 else high if best > high else best
        if not value < math.inf:
            best = 0

        stretched, *positions, phase = stretch(best)
        if best < 1e-3 or best > high - 1e-3:
            warnings.warn("The distance of the grating stretcher is too close to the edge of the distance "
                          "range used in the optimization.", RuntimeWarning, stacklevel=2)
        if verbose:
            raise NotImplementedError(_VERBOSE)

        considered = _considered(pulse, stretched, theta_out)
        if stretcher_type == "single-Offner":
            y, leftmost, rightmost, convex = positions
            sizes = [optics.edges(y, considered), optics.extent(y, considered) * math.cos(theta_in),
                     [optics.cell(optics.edges(edge, considered)) for edge in (leftmost, rightmost)],
                     optics.extent(convex, considered)]
        elif stretcher_type == "double-Offner":
            angles = np.where(considered, theta_out.real, 0)
            grating = optics.extent(best * o.tan(angles), considered)
            concave = optics.extent(2 * R * angles, considered)
            sizes = [grating, grating * math.cos(theta_in), concave, concave / 2]
        else:
            sizes = _lens_sizes(positions or _missing_positions(considered), considered, theta_in)
        stretched, recover_info = pulse.recovered(stretched, phase)
    return (optics.cell(best), stretched,
            *(size if isinstance(size, list) else optics.cell(size) for size in sizes), recover_info)


def pulse_stretcher_addAnomalousDispersion(
    stretcher_type, desired_duration, theta_in, wavelength0, time, field, grating_spacing, *varargin,
    findpeaks=None,
):
    """Find the distance that stretches a pulse to ``desired_duration`` (ps).

    Optional arguments are ``verbose, global_opt, m``, after ``focal_length``
    for a Martinez stretcher.  As in the source a lone focal length is then
    read as ``verbose``, whose display is outside this port.
    ``global_opt`` changes nothing here, as for the normal stretcher.

    Return distance, field, grating size, roof-mirror size, the two lens sizes
    of a Martinez stretcher, and the two recovery factors.
    """
    if stretcher_type not in ("Treacy-r", "Treacy-t", "Martinez"):
        raise ValueError("The value of stretcher_type is wrong.")
    focal_length = 0
    if stretcher_type == "Martinez":
        if not varargin:
            raise ValueError('Martinez stretcher needs an extra "focal length" input argument.')
        focal_length = optics.scalar(varargin[0])
        if len(varargin) > 1:  # kept as in the source: a lone focal length stays in place
            varargin = varargin[1:]
    optional = [optics.scalar(value) for value in varargin]
    verbose, _, m = (optional + [False, False, -1][len(optional):])[:3]
    desired_duration, theta_in, wavelength0, spacing = map(
        optics.scalar, (desired_duration, theta_in, wavelength0, grating_spacing))
    optics.refuse_undefined(
        (desired_duration, wavelength0, spacing, focal_length, m), (theta_in,), (spacing, wavelength0))

    with o.Transforms() as transforms:
        pulse = optics.Pulse(transforms, time, field, wavelength0, True)
        theta_out = o.asin(optics.diffracted(pulse.wavelength, spacing, theta_in, m))

        def stretch(distance):
            if stretcher_type != "Martinez":
                if distance > 0:
                    return optics.treacy(pulse, stretcher_type, distance, theta_in, theta_out, spacing, m,
                                         finish=_stretched)
            elif distance > focal_length:
                return optics.martinez(
                    pulse, distance, theta_in, theta_out, spacing, focal_length, m, _stretched)
            return _stretched(pulse, pulse.field_w), np.zeros(theta_out.size)

        def distance_to_wish(distance):
            return abs(optics.width(findpeaks, stretch(distance)[0], pulse.time) - desired_duration)

        start = _start(pulse, desired_duration, spacing, theta_in, m, 1)
        if start is None:
            optics.refuse_complex_start(stretch, focal_length + 1.0)
        best, value = optics._fminsearch(distance_to_wish, start + focal_length, 1e-20)
        if best < 0 or not value < math.inf:
            best = 0

        stretched, *positions, phase = stretch(best)
        if best < focal_length + 1e-3:
            warnings.warn("The distance of the grating stretcher is too close to zero.",
                          RuntimeWarning, stacklevel=2)
        if verbose:
            raise NotImplementedError(_VERBOSE)

        considered = _considered(pulse, stretched, theta_out)
        positions = positions or _missing_positions(considered)
        if stretcher_type == "Martinez":
            sizes = _lens_sizes(positions, considered, theta_in)
        else:
            size = optics.extent(positions[0], considered)
            sizes = [size, size * math.cos(theta_in)]
        stretched, recover_info = pulse.recovered(stretched, phase)
    return (optics.cell(best), stretched, *map(optics.cell, sizes), recover_info)


__all__ = ["pulse_stretcher_addAnomalousDispersion", "pulse_stretcher_addNormalDispersion"]
