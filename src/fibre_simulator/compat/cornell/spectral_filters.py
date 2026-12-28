"""Literal CPU ports of Cornell MMTools spectral filters."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ._octave_elementwise import real_exponential, real_power, stored
from ._step_arithmetic import fft, ifft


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


def _transform(values, transform):
    array = _matlab_array(values)
    axis = _first_nonsingleton_axis(array)
    if axis == 0 and array.dtype in (np.dtype("float64"), np.dtype("complex128")):
        # The last bits of Octave: a filter that removes nearly all of a pulse
        # leaves a field no larger than the rounding of the one before it.
        return {np.fft.fft: fft, np.fft.ifft: ifft}[transform](array)
    return transform(array, axis=axis)


def _column_broadcast(values, dimensions):
    array = np.asarray(values).reshape(-1, 1)
    return array.reshape(array.shape + (1,) * (dimensions - 2))


def _scalar(value):
    return np.asarray(value).item()


def _text(value):
    scalar = _scalar(value)
    if isinstance(scalar, bytes):
        return scalar.decode()
    return str(scalar)


def _input_fields(input, function_name):
    if not isinstance(input, Mapping):
        raise TypeError(
            "Unlike most auxiliary functions, "
            f"{function_name} requires that the input be a struct with at "
            "least fields and dt"
        )
    return _matlab_array(input["fields"]), input["dt"]


def _output(dt, fields, rejected_fields):
    return {
        "dt": dt,
        "fields": stored(fields),
        "rejected_fields": stored(rejected_fields),
    }


def _apply_profile(input_field, profile, rejected_profile):
    spectrum = _transform(input_field, np.fft.ifft)
    multiplier = _column_broadcast(profile, spectrum.ndim)
    transmitted = _transform(multiplier * spectrum, np.fft.fft)
    rejected = _transform(
        _column_broadcast(rejected_profile, spectrum.ndim) * spectrum,
        np.fft.fft,
    )
    return transmitted, rejected


def _nthroot(value, degree):
    degree = _scalar(degree)
    if not np.isfinite(degree) or degree == 0 or int(degree) != degree:
        raise ValueError("N must be an integer not equal to zero")
    degree = int(degree)
    values = np.asarray(value)
    if degree % 2 == 0 and np.any(values < 0):
        raise ValueError("X must not contain negative values if N is even")
    if degree < 0:
        return 1 / _nthroot(values, -degree)
    if degree == 3:
        return np.cbrt(values)
    root = real_power(np.abs(values), 1 / degree) * np.sign(values)
    if root.size == 1 and not root.item():
        return root
    # Octave takes one Newton step, and keeps the value itself where it fails.
    with np.errstate(all="ignore"):
        root = ((degree - 1) * root + values / real_power(root, degree - 1)) / degree
    return np.where(np.isfinite(root), root, values)


def _power(base, exponent):
    """The C library's power serves real doubles only."""

    if np.asarray(base).dtype != np.float64:
        return np.asarray(base) ** exponent
    return real_power(base, exponent)


def _gaussian_figure(input_field, frequencies, profile, point_count, dt):
    import matplotlib.pyplot as plt

    figure = plt.figure(num="Filter")
    axis = figure.add_subplot(1, 1, 1)
    shifted_frequencies = np.fft.fftshift(frequencies, axes=0).reshape(-1)
    unit_factor = (point_count * dt) ** 2 / 1e3
    last_field = input_field[:, :, -1] if input_field.ndim >= 3 else input_field
    spectrum = (
        np.abs(
            np.fft.fftshift(
                _transform(last_field, np.fft.ifft), axes=0
            )
        )
        ** 2
        * unit_factor
    )
    first = axis.plot(
        shifted_frequencies, np.sum(spectrum, axis=1), linewidth=2
    )[0]
    shifted_profile = np.fft.fftshift(profile, axes=0).reshape(-1, 1)
    second = axis.plot(
        shifted_frequencies,
        np.sum(spectrum * shifted_profile**2, axis=1),
        "--",
        linewidth=2,
    )[0]
    axis.set_xlabel("Frequency (THz)")
    axis.set_ylabel("Intensity (nJ/THz)")
    axis.set_title("Spectral filter")
    axis.tick_params(labelsize=14)
    figure.canvas.draw()
    return figure, first, second


def gaussian_spectral_filter(
    input,
    f0,
    center_lambda,
    bandwidth_lambda,
    *optional,
):
    """Apply Cornell's wavelength-parameterized Gaussian spectral filter."""

    input_field, dt = _input_fields(input, "gaussian_spectral_filter")
    options = [1, False]
    for index, value in enumerate(optional):
        if index < len(options):
            options[index] = value
        else:
            options.append(value)
    gaussian_exponent, verbose = options[:2]
    gaussian_exponent = _scalar(gaussian_exponent)
    if np.floor(gaussian_exponent) != gaussian_exponent:
        raise ValueError("Gaussian exponent needs to be an integer.")

    light_speed = 299792.458
    point_count = input_field.shape[0]
    dt_scalar = _scalar(dt)
    indices = np.linspace(
        -np.floor(point_count / 2),
        np.floor((point_count - 1) / 2),
        point_count,
    )
    frequencies = _scalar(f0) + np.fft.ifftshift(indices).reshape(-1, 1) / (
        point_count * dt_scalar
    )
    f_small = light_speed / (
        _scalar(center_lambda) + _scalar(bandwidth_lambda) / 2
    )
    f_large = light_speed / (
        _scalar(center_lambda) - _scalar(bandwidth_lambda) / 2
    )
    frequency_fwhm = f_large - f_small
    frequency_width = frequency_fwhm / (2 * np.sqrt(np.log(2)))
    center_frequency = light_speed / _scalar(center_lambda)
    doubled_exponent = 2 * gaussian_exponent
    profile = real_exponential(
        -_power(frequencies - center_frequency, doubled_exponent)
        / (2 * real_power(frequency_width, doubled_exponent))
    )
    rejected_profile = np.emath.sqrt(1 - profile**2)
    fields, rejected_fields = _apply_profile(
        input_field, profile, rejected_profile
    )
    output = _output(dt, fields, rejected_fields)
    figure = None
    if bool(_scalar(verbose)):
        figure, _, _ = _gaussian_figure(
            input_field, frequencies, profile, point_count, dt_scalar
        )
    return output, figure


def edgepass_spectral_filter(
    type,
    input,
    f0,
    cutonoff_lambda,
    *optional,
):
    """Apply Cornell's wavelength-oriented low- or high-pass edge filter."""

    input_field, dt = _input_fields(input, "edgepass_spectral_filter")
    options = [0.15, False, 4, 1]
    for index, value in enumerate(optional):
        if index < len(options):
            options[index] = value
        else:
            options.append(value)
    cutonoff_slope, verbose, optical_density, gaussian_exponent = options[:4]
    slope = _scalar(cutonoff_slope)
    optical_density = _scalar(optical_density)
    gaussian_exponent = _scalar(gaussian_exponent)

    point_count = input_field.shape[0]
    dt_scalar = _scalar(dt)
    indices = np.linspace(
        -point_count / 2, point_count / 2 - 1, point_count
    )
    frequencies = _scalar(f0) + np.fft.ifftshift(indices).reshape(-1, 1) / (
        point_count * dt_scalar
    )

    doubled_exponent = 2 * gaussian_exponent
    frequency_width = (
        (2 * gaussian_exponent - 1)
        / slope
        * _nthroot(
            gaussian_exponent / (2 * gaussian_exponent - 1),
            doubled_exponent,
        )
        * real_exponential(
            -(2 * gaussian_exponent - 1) / doubled_exponent
        )
    )
    kind = _text(type)
    if kind == "lowpass":
        center_frequency = (
            299792.458 / _scalar(cutonoff_lambda)
            + frequency_width
            * _nthroot(np.log(2), doubled_exponent)
        )
    elif kind == "highpass":
        center_frequency = (
            299792.458 / _scalar(cutonoff_lambda)
            - frequency_width
            * _nthroot(np.log(2), doubled_exponent)
        )
    else:
        raise UnboundLocalError(
            "local variable 'center_f' referenced before assignment"
        )

    profile = real_exponential(
        -_power(frequencies - center_frequency, doubled_exponent)
        / (2 * real_power(frequency_width, doubled_exponent))
    )
    if kind == "lowpass":
        profile[frequencies >= center_frequency] = 1
    else:
        profile[frequencies <= center_frequency] = 1
    profile[profile < 10 ** (-optical_density)] = 10 ** (
        -optical_density
    )
    fields, rejected_fields = _apply_profile(
        input_field, profile, 1 - profile
    )
    output = _output(dt, fields, rejected_fields)
    if bool(_scalar(verbose)):
        raise NotImplementedError(
            "edgepass verbose profile requires MATLAB yyaxis; "
            "GNU Octave 8.4.0 has no yyaxis"
        )
    return output, None


def Lyot_spectral_filter(
    input,
    f0,
    target_wavelength,
    thickness,
    *optional,
):
    """Apply Cornell's hard-coded birefringent Lyot transmission."""

    input_field, dt = _input_fields(input, "Lyot_spectral_filter")
    options = [True, 0.0088]
    for index, value in enumerate(optional):
        if index < len(options):
            options[index] = value
        else:
            options.append(value)
    verbose, birefringence = options[:2]
    birefringence = _scalar(birefringence)

    point_count = input_field.shape[0]
    dt_scalar = _scalar(dt)
    indices = np.linspace(
        -point_count / 2, point_count / 2 - 1, point_count
    )
    frequencies = _scalar(f0) + np.fft.ifftshift(indices).reshape(-1, 1) / (
        point_count * dt_scalar
    )

    light_speed = 299792458
    phase_retardation = (
        2
        * np.pi
        * birefringence
        * (frequencies * 1e12)
        / light_speed
        * (_scalar(thickness) * 1e-3)
    )
    birefringent_angle = -np.pi / 4
    target_phase_retardation = np.mod(
        2
        * np.pi
        * birefringence
        / (_scalar(target_wavelength) * 1e-9)
        * (_scalar(thickness) * 1e-3),
        2 * np.pi,
    )
    polarizer_angle = -np.mod(target_phase_retardation, 2 * np.pi) / 2

    cosine = np.cos(birefringent_angle)
    sine = np.sin(birefringent_angle)
    phase = np.exp(1j * phase_retardation)
    common = np.exp(-1j * phase_retardation / 2)
    first = common * (cosine**2 + phase * sine**2)
    second = common * ((1 - phase) * cosine * sine)

    quarter_angle = birefringent_angle + np.pi / 4
    cosine = np.cos(quarter_angle)
    sine = np.sin(quarter_angle)
    quarter_common = np.exp(-1j * np.pi / 4)
    mixed = (1 - 1j) * sine * cosine
    quarter_first = quarter_common * (
        (cosine**2 + 1j * sine**2) * first + mixed * second
    )
    quarter_second = quarter_common * (
        mixed * first + (sine**2 + 1j * cosine**2) * second
    )

    cosine = np.cos(polarizer_angle)
    sine = np.sin(polarizer_angle)
    polarized_first = (
        quarter_first * cosine**2
        + quarter_second * cosine * sine
    )
    polarized_second = (
        quarter_first * cosine * sine
        + quarter_second * sine**2
    )
    profile = np.abs(polarized_first) ** 2 + np.abs(polarized_second) ** 2
    fields, rejected_fields = _apply_profile(
        input_field, profile, 1 - profile
    )
    output = _output(dt, fields, rejected_fields)
    if bool(_scalar(verbose)):
        raise NotImplementedError(
            "Lyot verbose profile requires MATLAB yyaxis; "
            "GNU Octave 8.4.0 has no yyaxis"
        )
    return output, None


__all__ = [
    "Lyot_spectral_filter",
    "edgepass_spectral_filter",
    "gaussian_spectral_filter",
]
