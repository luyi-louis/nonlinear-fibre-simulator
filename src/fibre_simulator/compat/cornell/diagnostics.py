"""Literal NumPy ports of Cornell MMTools pulse diagnostics."""

from __future__ import annotations

import numpy as np

from . import _octave_rounding as rounding
from . import _step_arithmetic as arithmetic


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _first_nonsingleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1),
        0,
    )


def _pad_trailing_dimensions(array, dimensions):
    array = _matlab_array(array)
    if array.ndim < dimensions:
        return array.reshape(array.shape + (1,) * (dimensions - array.ndim))
    return array


def _matlab_binary(left, right, operation):
    left = _matlab_array(left)
    right = _matlab_array(right)
    dimensions = max(left.ndim, right.ndim)
    return operation(
        _pad_trailing_dimensions(left, dimensions),
        _pad_trailing_dimensions(right, dimensions),
    )


def _matlab_trapz(x, y):
    values = _matlab_array(y)
    axis = _first_nonsingleton_axis(values)
    coordinates = np.asarray(x).reshape(-1, order="F")
    values = np.moveaxis(values, axis, 0)
    steps = np.diff(coordinates).reshape((-1,) + (1,) * (values.ndim - 1))
    # Octave adds in order; np.trapz adds by blocks and rounds differently.
    terms = steps * (values[:-1] + values[1:])
    if not terms.shape[0]:
        terms = np.zeros((1,) + values.shape[1:], dtype=terms.dtype)
    integrated = 0.5 * np.cumsum(terms, axis=0)[-1:]
    return np.moveaxis(integrated, 0, axis)


def _matlab_ifft(values):
    values = _matlab_array(values)
    axis = _first_nonsingleton_axis(values)
    if axis == 0 and values.dtype in (np.dtype("float64"), np.dtype("complex128")):
        return arithmetic.ifft(values)  # FFTW, as Octave
    transformed = np.fft.ifft(values, axis=axis)
    if values.dtype in (np.dtype("float32"), np.dtype("complex64")):
        transformed = transformed.astype(np.complex64)
    return transformed


def _matlab_sqrt(values):
    return np.emath.sqrt(values)


def _matlab_text(value):
    scalar = np.asarray(value).item()
    if isinstance(scalar, bytes):
        return scalar.decode()
    return str(scalar)


def calc_RMS(x, y):
    """Return Cornell's trapezoidal RMS width and first moment."""

    coordinates = _matlab_array(x)
    values = _matlab_array(y)
    if coordinates.ndim == 2 and coordinates.shape[0] == 1:
        coordinates = coordinates.T

    area = _matlab_trapz(coordinates, values)
    first_integrand = _matlab_binary(coordinates, values, np.multiply)
    second_integrand = _matlab_binary(
        coordinates * coordinates, values, np.multiply
    )
    T1 = _matlab_trapz(coordinates, first_integrand) / area
    T2 = _matlab_trapz(coordinates, second_integrand) / area
    RMS = _matlab_sqrt(T2 - T1**2)
    return RMS, T1


def calc_spectrum(fields, time_window, f):
    """Compute Cornell's frequency and wavelength spectral densities."""

    light_speed = 299792458 * 1e-12
    frequencies = _matlab_array(f)
    wavelength = light_speed / frequencies * 1e9
    factor_correct_unit = np.asarray(time_window) ** 2 / 1e3
    spectrum = (
        rounding.power(np.fft.fftshift(_matlab_ifft(fields), axes=0))
        * factor_correct_unit
    )
    factor = (light_speed * 1e9) / wavelength**2
    spectrum_wavelength = _matlab_binary(spectrum, factor, np.multiply)
    return spectrum, spectrum_wavelength


def calc_duration_bandwidth(t, wavelength_f, field, wavelength_f_type):
    """Return Cornell's thresholded Gaussian-equivalent pulse widths."""

    field_array = _matlab_array(field)
    intensity = rounding.power(field_array)
    intensity_maximum = np.max(
        intensity,
        axis=_first_nonsingleton_axis(intensity),
        keepdims=True,
    )
    intensity[intensity < intensity_maximum / 50] = 0

    spectrum = rounding.power(
        np.fft.fftshift(_matlab_ifft(field_array), axes=0)
    )
    spectrum_maximum = np.max(
        spectrum,
        axis=_first_nonsingleton_axis(spectrum),
        keepdims=True,
    )
    spectrum[spectrum < spectrum_maximum / 50] = 0

    if _matlab_text(wavelength_f_type) == "wavelength":
        light_speed = 299792.458
        coordinates = _matlab_array(wavelength_f)
        factor = light_speed / coordinates**2
        spectrum = _matlab_binary(spectrum, factor, np.multiply)

    duration, _ = calc_RMS(t, intensity)
    bandwidth, _ = calc_RMS(wavelength_f, spectrum)
    RMS2fwhm = 2 * np.sqrt(np.log(2)) * np.sqrt(2)
    return duration * RMS2fwhm, bandwidth * RMS2fwhm


def _cartesian_polarization(fields, ellipticity_of_birefringence):
    fields = _matlab_array(fields)
    if fields.shape[1] != 2:
        raise ValueError('"fields" should be of the size (N,2).')
    ellipticity = np.asarray(ellipticity_of_birefringence).item()
    first = fields[:, 0:1, ...]
    second = fields[:, 1:2, ...]
    if ellipticity == 0:
        return fields, first, second
    denominator = _matlab_sqrt(1 + ellipticity**2)
    # NumPy divides by a real number through its reciprocal; Octave does not.
    x = rounding.quotient(
        first + rounding.product(ellipticity, second), denominator
    )
    y = rounding.quotient(
        rounding.product(-1j, rounding.product(ellipticity, first) - second),
        denominator,
    )
    return fields, x, y


def _atan2(ordinate, abscissa):
    """The C library's function, zero signs kept."""

    point = np.empty(np.shape(abscissa), dtype=np.complex128)
    point.real, point.imag = abscissa, ordinate
    return rounding.angle(point)


def _matlab_mod(values, modulus):
    """Octave's ``mod``: a quotient within one rounding of an integer gives zero."""

    quotient = values / modulus
    nearest = np.rint(quotient)
    with np.errstate(divide="ignore", invalid="ignore"):
        whole = (quotient == nearest) | (
            np.abs((quotient - nearest) / nearest) < np.finfo(float).eps
        )
    return np.where(whole, 0.0, values - modulus * np.floor(quotient))


def calc_Stokes_parameters(t, fields, ellipticity_of_birefringence):
    """Calculate Cornell's integrated Stokes vector in its historical units."""

    fields, x, y = _cartesian_polarization(
        fields, ellipticity_of_birefringence
    )
    cross_term = rounding.product(x, np.conjugate(y))
    I = rounding.power(x) + rounding.power(y)
    Q = rounding.power(x) - rounding.power(y)
    U = 2 * np.real(cross_term)
    V = -2 * np.imag(cross_term)
    if fields.shape[0] != 1:
        I = _matlab_trapz(t, I)
        Q = _matlab_trapz(t, Q)
        U = _matlab_trapz(t, U)
        V = _matlab_trapz(t, V)
    return np.concatenate((I, Q, U, V), axis=1) / 1e3


def calc_ellipticity(fields, ellipticity_of_birefringence):
    """Return Cornell's four pointwise polarization-angle diagnostics."""

    _, x, y = _cartesian_polarization(
        fields, ellipticity_of_birefringence
    )
    cross_term = rounding.product(x, np.conjugate(y))
    Q = rounding.power(x) - rounding.power(y)
    U = 2 * np.real(cross_term)
    V = -2 * np.imag(cross_term)
    psi = _atan2(U, Q) / 2
    chi = _atan2(V, np.sqrt(Q * Q + U * U)) / 2
    phi = _matlab_mod(rounding.angle(x) - rounding.angle(y), 2 * np.pi)
    theta = _atan2(rounding.magnitude(y), rounding.magnitude(x))
    return tuple(value * 180 / np.pi for value in (phi, theta, psi, chi))


def get_Aeff(SR):
    """Invert Cornell's quadruple self-overlap diagonal for every fibre."""

    overlaps = _matlab_array(SR)
    overlaps = _pad_trailing_dimensions(overlaps, 5)
    number_of_fibres = overlaps.shape[4]
    number_of_modes = overlaps.shape[0]
    dtype = np.complex128 if np.iscomplexobj(overlaps) else np.float64
    effective_area = np.zeros(
        (1, number_of_modes, number_of_fibres), dtype=dtype
    )
    for fibre in range(number_of_fibres):
        for mode in range(number_of_modes):
            effective_area[0, mode, fibre] = np.divide(
                np.array(1, dtype=overlaps.dtype),
                overlaps[mode, mode, mode, mode, fibre],
            )
    return effective_area


__all__ = [
    "calc_RMS",
    "calc_Stokes_parameters",
    "calc_duration_bandwidth",
    "calc_ellipticity",
    "calc_spectrum",
    "get_Aeff",
]
