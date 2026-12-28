"""Literal port of Cornell pulse_compressor: best distance of ten compressors.

The search is Octave 8.4.0's ``fminsearch``; nothing here is claimed equal to
MATLAB.  Contract: docs/contracts/cornell-pulse-compressor-search.md.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import _grating_search_optics as optics
from . import _octave_rounding as o
from .materials import Sellmeier_coefficients
from .transform_limited import calc_transform_limited


_REQUIRED = {
    "Treacy-r": 1, "Treacy-t": 1, "Treacy-beta2": 1, "prism": 2, "grism1": 3, "grism2": 3,
    "Offner1": 2, "Offner3": 2, "Offner2": 3, "Martinez": 2,
}
_TOO_SMALL = "The distance of the grating compressor is too small."
_NOTHING_CROSSES = ("no spectral component crosses the prism: operator /: nonconformant arguments "
                    "(op1 is 1x0, op2 is 0x1)")
_LENS_TOO_CLOSE = "The distance between the grating and the lens is too small."
_TRY_GLOBAL = r"Try running with global optimization.\n"  # two characters: Octave prints them as they are
_NEAR_EDGE = ("The distance of the grating compressor is too close to the edge of the distance range "
              "used in the optimization.")


def _index(material):
    """Refractive index at wavelengths in micrometres; complex inside a resonance."""
    a, b = (np.asarray(values, dtype=float).reshape(1, -1) for values in Sellmeier_coefficients(material))

    def index(wavelength):
        squared = np.square(np.asarray(wavelength, dtype=float).reshape(-1, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            terms = a * squared / (squared - b * b)
            return o.square_root(1 + np.cumsum(terms, axis=1)[:, -1])

    return index


def _local_optimum(peak_intensity, start, low, high):
    """Search, then bring the result back to the bounds; the value is not updated."""
    best, value = optics._fminsearch(lambda d: -peak_intensity(d), start, 1e-10)
    if best < low:
        best = low
    elif best > high:
        best = high
    return best, value


def _optimise(pulse, dechirp, start, low, high, global_opt):
    def peak_intensity(distance):
        return np.max(o.power(dechirp(distance)[0]))

    best, value = _local_optimum(peak_intensity, start, low, high)
    if global_opt:
        limited = calc_transform_limited(pulse.field[:, None])
        if peak_intensity(best) < np.max(np.abs(limited) ** 2) * 0.5:
            raise NotImplementedError(
                "global_opt: the local optimum is below half the transform-limited peak and "
                "MATLAB's Global Optimization Toolbox is unavailable")
    # Kept as in the source: without a global search the second candidate is distance 0, value 0.
    return best if value < 0 else 0


def _positive_start(start):
    if start is None:
        return 0.1  # complex guess
    return 0 if start < 0 else start


def _warn_near(distance, low, high, message, global_opt):
    if distance < low + 1e-3 or distance > high - 1e-3:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        if not global_opt:
            warnings.warn(_TRY_GLOBAL, RuntimeWarning, stacklevel=3)


def _considered(spectrum_field, angles, wavelength):
    intensity = o.power(spectrum_field)
    return (intensity > np.max(intensity) / 1e4) & (np.imag(angles) == 0) & (wavelength > 0)


def _spectrum(pulse, field):
    return np.fft.fftshift(pulse.transforms.ifft(field))


def _treacy(kind, theta_in, pulse, spacing, m, global_opt, findpeaks):
    sine = optics.diffracted(
        np.full(1, pulse.wavelength_c) if kind == "Treacy-beta2" else pulse.wavelength, spacing, theta_in, m)
    theta_out = o.asin_complex(sine)

    def dechirp(distance):
        return optics.treacy(pulse, kind, distance, theta_in, theta_out, spacing, m)

    curvature = optics.spectral_curvature(pulse)
    per_metre = optics.grating_curvature(m, pulse.wavelength_c, spacing, theta_in, np.pi)
    start = _positive_start(None if per_metre is None else optics.divided(curvature, per_metre))
    best = _optimise(pulse, dechirp, start, 0, math.inf, global_opt)
    field, y, phase = dechirp(best)
    duration = optics.width(findpeaks, field, pulse.time) * 1e3
    _warn_near(best, 0, math.inf, _TOO_SMALL, global_opt)
    sizes = [0.0, 0.0]
    if kind != "Treacy-beta2":
        size = optics.extent(y, _considered(_spectrum(pulse, field), theta_out, pulse.wavelength))
        sizes = [size, size * math.cos(theta_in)]
    return best, duration, field, phase, sizes


def _prism_field(pulse, separation, max_theta4, alpha, theta_in, theta2, theta3, theta4, n):
    wavelength, field_w = pulse.wavelength, pulse.field_w
    if not separation > 0:
        still = np.zeros(theta4.size)
        return optics.centred(pulse, field_w), still, still, still
    outside = (theta4.imag != 0) | (wavelength < 0)
    rejected = outside | optics.weak(field_w)
    optics.reject(rejected)
    field_w = np.where(rejected, 0, field_w)
    theta2, theta3, theta4 = (np.where(outside, 0, angle.real) for angle in (theta2, theta3, theta4))

    dh = separation * (o.tan(theta4) * math.cos(alpha / 2) - math.sin(alpha / 2))
    max_dh = separation * (math.tan(max_theta4) * math.cos(alpha / 2) - math.sin(alpha / 2))
    y = max_dh - dh
    y2 = y * (1 / math.cos(alpha / 2)) * o.cos(theta3) / o.cos(theta2)
    ls = separation * o.sec(theta4)
    lp = 2 * y * math.sin(alpha / 2) / o.cos(theta2)
    lM = (-y * (math.cos(alpha) + math.sin(alpha) * o.tan(theta2)) / math.cos(alpha / 2)
          * math.sin(theta_in))
    distance = (ls + lp * np.where(outside, 0, n.real) + lM) * 1e9
    phase = optics.round_trip(optics.TWO_PI / wavelength * distance, ~outside)
    phase[y < 0] = 0  # these rays pass over the apex of the second prism
    return optics.centred(pulse, field_w, phase), y, y2, phase


def _prism(pulse, alpha, material, global_opt, findpeaks):
    wavelength, center = pulse.wavelength, pulse.wavelength_c
    index = _index(material)
    n, n_c = index(wavelength / 1e3), index(center / 1e3)[0]
    theta_in = o.asin(n_c * math.sin(alpha / 2))
    if np.iscomplexobj(theta_in):  # no minimum deviation at the centre of the spectrum
        raise ValueError(_NOTHING_CROSSES)
    theta_in = float(theta_in)
    theta2 = o.asin(o.quotient(math.sin(theta_in), n))
    theta3 = alpha - theta2
    theta4 = o.asin(o.product(n, o.sin(theta3)))

    considered = _considered(pulse.field_w, theta4, wavelength)
    if not np.any(considered):
        raise ValueError(_NOTHING_CROSSES)
    max_theta4 = float(np.max(theta4[considered].real))

    around = index((center + np.array([-1.0, 0.0, 1.0])) / 1e3)
    Dn = float(o.total(around * np.array([-1 / 2, 0, 1 / 2])) / 1e-9)
    Dn2 = float(o.total(around * np.array([1.0, -2.0, 1.0])) / math.pow(1e-9, 2))
    n_c = float(n_c)
    theta4_c = math.asin(n_c * math.sin(alpha - math.asin(math.sin(theta_in) / n_c)))

    def dechirp(distance):
        return _prism_field(pulse, distance, max_theta4, alpha, theta_in, theta2, theta3, theta4, n)

    c = optics.LIGHT_SPEED
    start = (-optics.spectral_curvature(pulse) * 1e-30 / math.pow(center * 1e-9, 3)
             * (2 * np.pi * math.pow(c * 1e3, 2)) / (4 * (1 / math.cos(max_theta4)))
             / ((Dn2 + (2 * n_c - 1 / math.pow(n_c, 3)) * math.pow(Dn, 2)) * math.sin(max_theta4 - theta4_c)
                - 2 * math.pow(Dn, 2) * math.cos(max_theta4 - theta4_c)))
    best = _optimise(pulse, dechirp, _positive_start(start), 0, math.inf, global_opt)
    field, y, y2, phase = dechirp(best)
    duration = optics.width(findpeaks, field, pulse.time) * 1e3
    _warn_near(best, 0, math.inf, _TOO_SMALL, global_opt)
    sizes = [optics.extent(y, considered), optics.extent(y2, considered) * math.cos(theta_in), theta_in]
    return best, duration, field, phase, sizes


def _grism_field(pulse, kind, separation, considered, max_theta, alpha, beta, theta_in, angles, n, spacing, m):
    wavelength, field_w = pulse.wavelength, pulse.field_w
    if not separation > 0:
        still = np.zeros(wavelength.size)
        return optics.centred(pulse, field_w), still, still, still
    optics.reject(~considered)
    field_w = np.where(considered, field_w, 0)
    theta2, theta3, theta4, *others = (np.where(considered, angle.real, 0) for angle in angles)
    n = np.where(considered, n.real, 0)
    if kind == "grism1":
        dh = separation * (o.tan(theta4) * math.cos(alpha) - math.sin(alpha))
        xdh = separation * (math.tan(max_theta) * math.cos(alpha) - math.sin(alpha)) - dh
        on_grating = xdh * (1 / math.cos(alpha)) * o.cos(theta3) / o.cos(theta2)
        ls = separation * o.sec(theta4)
        lp = xdh / o.cos(theta2) * math.tan(alpha)
        lM = (xdh * (math.cos(alpha) - math.sin(alpha) * o.tan(theta2)) * (1 / math.cos(alpha))
              * math.sin(theta_in))
        distance = (ls + lp * n + lM) * 1e9
    else:
        theta5, theta6 = others
        dh = separation * (o.tan(theta6) * math.cos(alpha / 2) - math.sin(alpha / 2))
        xdh = separation * (math.tan(max_theta) * math.cos(alpha / 2) - math.sin(alpha / 2)) - dh
        y1 = xdh * (1 / math.cos(alpha / 2))
        y2 = y1 * o.cos(theta5) / o.cos(theta4)
        y3 = np.max(y2[considered])
        on_grating = (y3 - y2) / o.cos(theta2) * o.cos(theta3)
        ls = separation * o.sec(theta6)
        lp = y1 * math.sin(alpha) / o.cos(theta4)
        lpg = (y3 - y2) / o.cos(theta2) * math.sin(alpha / 2 + beta)
        lM = -on_grating * math.sin(theta_in)
        distance = (ls + lp * n + lpg + lM) * 1e9
    grating_phase = m * 2 * np.pi * on_grating / spacing
    propagation_phase = optics.TWO_PI / wavelength * distance
    phase = np.where(considered, 2 * (propagation_phase + grating_phase), 0)
    phase[xdh < 0] = 0  # these rays pass over the apex of the second prism
    return optics.centred(pulse, field_w, phase), xdh, on_grating * math.cos(theta_in), phase


def _grism(kind, theta_in, pulse, spacing, alpha, material, m, global_opt, findpeaks):
    wavelength, center = pulse.wavelength, pulse.wavelength_c
    index = _index(material)
    n = index(wavelength / 1e3)
    sine = m * wavelength * 1e-9 / spacing + math.sin(theta_in)
    beta = None
    if kind == "grism1":
        theta2 = o.asin(o.quotient(sine, n))
        theta3 = alpha + theta2
        theta4 = o.asin(o.product(n, o.sin(theta3)))
        angles = theta2, theta3, theta4
    else:
        n_c = index(center / 1e3)[0]
        theta2_c = o.asin(m * center * 1e-9 / spacing + math.sin(theta_in))
        beta = (theta2_c + o.asin(n_c * math.sin(alpha / 2)) - alpha / 2).item()
        theta2 = o.asin(sine)
        theta3 = alpha / 2 + beta - theta2
        theta4 = o.asin(o.quotient(o.sin(theta3), n))
        theta5 = alpha - theta4
        angles = theta2, theta3, theta4, theta5, o.asin(o.product(n, o.sin(theta5)))
    considered = _considered(pulse.field_w, angles[-1], wavelength)
    if isinstance(beta, complex):
        # The complex tilt cancels, by rounding only, on the central line: a single line has no
        # path along the tilt, so its real part is enough.
        if np.count_nonzero(considered) > 1:
            raise NotImplementedError(
                "grism2: the centre of the spectrum is not diffracted or has no minimum deviation")
        beta = beta.real
    max_theta = float(np.max(angles[-1][considered].real)) if np.any(considered) else math.nan

    def dechirp(distance):
        return _grism_field(
            pulse, kind, distance, considered, max_theta, alpha, beta, theta_in, angles, n, spacing, m)

    best = _optimise(pulse, dechirp, 0, 0, math.inf, global_opt)
    field, height, mirror, phase = dechirp(best)
    duration = optics.width(findpeaks, field, pulse.time) * 1e3
    _warn_near(best, 0, math.inf, _TOO_SMALL, global_opt)
    sizes = [optics.extent(height, considered), optics.extent(mirror, considered) * math.cos(theta_in)]
    return best, duration, field, phase, sizes


def _offner(kind, theta_in, pulse, spacing, R, offcenter, m, global_opt, findpeaks):
    theta_out = o.asin(optics.diffracted(pulse.wavelength, spacing, theta_in, m))
    aberrated = kind != "Offner3"

    def dechirp(value):
        if aberrated:
            pair = (0, value) if kind == "Offner1" else (value, offcenter)
            return optics.offner_with_aberration(pulse, *pair, theta_in, theta_out, spacing, R, m)
        return optics.offner_without_aberration(
            pulse, value, theta_in, theta_out, spacing, R, m, True, optics.centred)

    high = R * 0.9 if aberrated else 2 * R * 0.9
    low = -R * 0.9 if aberrated else -2 * R * 0.9
    # Kept as in the source: this guess only feeds the global search; the local one starts at zero.
    optics.spectral_curvature(pulse)
    best = _optimise(pulse, dechirp, 0, low, high, global_opt)
    field, *positions, phase = dechirp(best)
    duration = optics.width(findpeaks, field, pulse.time) * 1e3
    _warn_near(best, low, high, _NEAR_EDGE, global_opt)

    considered = _considered(_spectrum(pulse, field), theta_out, pulse.wavelength)
    if aberrated:
        y, leftmost, rightmost, convex = positions
        grating = optics.edges(y, considered)
        concave = [optics.cell(optics.edges(edge, considered)) for edge in (leftmost, rightmost)]
        sizes = [grating, grating * math.cos(theta_in), concave, optics.extent(convex, considered)]
    else:
        angles = np.where(considered, theta_out.real, 0)
        grating = optics.extent(best * o.tan(angles), considered)
        concave = optics.extent(2 * R * angles, considered)
        sizes = [grating, grating * math.cos(theta_in), concave, concave / 2]
    return best, duration, field, phase, sizes


def _martinez(theta_in, pulse, spacing, focal_length, m, global_opt, findpeaks):
    theta_out = o.asin(optics.diffracted(pulse.wavelength, spacing, theta_in, m))

    def dechirp(distance):
        if distance > 0:
            return optics.martinez(
                pulse, distance, theta_in, theta_out, spacing, focal_length, m, optics.centred)
        still = np.zeros(theta_out.size)
        return optics.centred(pulse, pulse.field_w), still, still, still, still

    curvature = optics.spectral_curvature(pulse)
    per_metre = optics.grating_curvature(m, pulse.wavelength_c, spacing, theta_in, optics.TWO_PI)
    if per_metre is None:
        optics.refuse_complex_start(dechirp, 1.0)
    start = optics.divided(curvature / 2, per_metre) + focal_length
    best = _optimise(pulse, dechirp, start, 0, math.inf, global_opt)
    field, lens1, lens2, grating, phase = dechirp(best)
    duration = optics.width(findpeaks, field, pulse.time) * 1e3
    _warn_near(best, 0, math.inf, _LENS_TOO_CLOSE, global_opt)
    considered = _considered(_spectrum(pulse, field), theta_out, pulse.wavelength)
    size1, size2, size = (optics.extent(values, considered) for values in (lens1, lens2, grating))
    return best, duration, field, phase, [size, size * math.cos(theta_in), size1, size2]


def pulse_compressor(compressor_type, theta_in, wavelength0, time, field, *arguments, findpeaks=None):
    """Find the distance that gives the highest peak and return the compressed pulse.

    ``arguments`` follow the source: grating spacing (m), apex angle (rad) and
    material, or radius or focal length (m) and off-centre distance (m), then
    the optional ``verbose, global_opt, use_gpu, m``.

    The source measures the duration with MATLAB's ``findpeaks``, absent here.
    Give a function ``findpeaks(values, positions, MinPeakHeight=,
    WidthReference=, MinPeakProminence=)`` that returns widths in picoseconds;
    without it the call fails where Octave fails, after the search.

    Return distance (m), duration (fs), field, the sizes of the optics (m) and
    the two factors that recover the input field.
    """
    if compressor_type not in _REQUIRED:
        raise ValueError("The value of compressor_type is wrong.")
    required = _REQUIRED[compressor_type]
    if len(arguments) < required:
        raise IndexError(f"index ({len(arguments) + 1}): out of bound; value {len(arguments) + 1} "
                         f"out of bound {len(arguments)}")
    values = [value if isinstance(value, str) else optics.scalar(value) for value in arguments[:required]]
    optional = [optics.scalar(value) for value in arguments[required:]]
    verbose, global_opt, use_gpu, m = (optional + [False, False, False, -1][len(optional):])[:4]
    if use_gpu:
        raise NotImplementedError("gpuArray is outside the CPU profile")
    wavelength0 = optics.scalar(wavelength0)
    angles = [values[required - 2]] if compressor_type.startswith(("prism", "grism")) else []
    if compressor_type != "prism":
        theta_in = optics.scalar(theta_in)
        angles.append(theta_in)
    optics.refuse_undefined(
        [m, wavelength0, *(value for value in values if not isinstance(value, str))], angles,
        [wavelength0, *(values[:1] if compressor_type != "prism" else ())])

    with o.Transforms() as transforms:
        pulse = optics.Pulse(transforms, time, field, wavelength0, False)
        options = global_opt, findpeaks
        if compressor_type.startswith("Treacy"):
            found = _treacy(compressor_type, theta_in, pulse, *values, m, *options)
        elif compressor_type == "prism":
            found = _prism(pulse, *values, *options)
        elif compressor_type.startswith("grism"):
            found = _grism(compressor_type, theta_in, pulse, *values, m, *options)
        elif compressor_type == "Martinez":
            found = _martinez(theta_in, pulse, *values, m, *options)
        else:
            spacing, R, offcenter = values if required == 3 else (*values, 0)
            found = _offner(compressor_type, theta_in, pulse, spacing, R, offcenter, m, *options)
        distance, duration, dechirped, phase, sizes = found
        if verbose:
            raise NotImplementedError("the Cornell figure of the compressed pulse is outside this port")
        dechirped, recover_info = pulse.recovered(dechirped, phase)
    return (optics.cell(distance), optics.cell(duration), dechirped,
            *(size if isinstance(size, list) else optics.cell(size) for size in sizes), recover_info)


__all__ = ["pulse_compressor"]
