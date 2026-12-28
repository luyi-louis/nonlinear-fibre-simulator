"""Pulse constructors faithful to the GPL-v3 Cornell MMTools source."""

from __future__ import annotations

import math
import random

import numpy as np

from . import _octave_rounding as rounding
from ._octave_elementwise import real_exponential, real_power
from ._step_arithmetic import fft, ifft, total
from .beam_metrics import _real_complex_multiply


def _real_if_real(values):
    """Octave stores a complex result as real once every imaginary part is zero."""

    values = np.asarray(values)
    if np.iscomplexobj(values) and not np.any(values.imag):
        return values.real
    return values


def _dimension(value):
    scalar = np.asarray(value).item()
    integer = int(scalar)
    if integer != scalar or integer < 0:
        raise ValueError("dimensions must be non-negative integers")
    return integer


def _matlab_power(base, exponent):
    base_array = np.asarray(base)
    exponent_array = np.asarray(exponent)
    if np.iscomplexobj(base_array) or np.iscomplexobj(exponent_array):
        return np.power(base_array.astype(np.complex128), exponent_array)
    exponent_scalar = exponent_array.item()
    if float(exponent_scalar).is_integer() or not np.any(base_array < 0):
        if base_array.dtype != np.float64:
            return np.power(base_array, exponent_scalar)
        return real_power(base_array, exponent_scalar)
    return np.power(base_array.astype(np.complex128), exponent_scalar)


def _matlab_sum(values):
    array = np.asarray(values)
    axis = next(
        (index for index, size in enumerate(array.shape) if size != 1),
        0,
    )
    return np.expand_dims(total(array, axis), axis)


def _coefficients_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _cell_text(value):
    array = np.asarray(value)
    if array.size != 1:
        return value
    scalar = array.item()
    if isinstance(scalar, bytes):
        return scalar.decode()
    return scalar


def _matlab_round_scalar(value):
    scalar = np.asarray(value).item()
    return np.sign(scalar) * np.floor(np.abs(scalar) + 0.5)


def _matlab_max_value(values):
    array = np.asarray(values)
    axis = next(
        (index for index, size in enumerate(array.shape) if size != 1),
        0,
    )
    if not np.iscomplexobj(array):
        return np.max(array, axis=axis, keepdims=True)
    magnitudes = np.abs(array)
    maximum = np.max(magnitudes, axis=axis, keepdims=True)
    candidates = magnitudes == maximum
    phases = np.where(candidates, np.angle(array), -np.inf)
    indices = np.argmax(phases, axis=axis, keepdims=True)
    return np.take_along_axis(array, indices, axis=axis)


_cosh = rounding._elementwise(math.cosh, np.cosh)  # Octave's sech is one over the C library's cosh


def _smooth_moving_average(values, span):
    array = np.asarray(values)
    count = array.shape[0]
    effective_span = min(int(span), count)
    if effective_span % 2 == 0:
        effective_span -= 1
    if effective_span <= 1:
        return array.copy()
    half_width = (effective_span - 1) // 2
    output = np.zeros_like(array)
    for index in range(count):
        local_half_width = min(half_width, index, count - index - 1)
        window = array[index - local_half_width : index + local_half_width + 1]
        # One term after another, as Octave's mean; NumPy adds by pairs.
        output[index] = np.cumsum(window, axis=0)[-1] / (2 * local_half_width + 1)
    return output


def build_MMgaussian(
    tfwhm,
    time_window,
    total_energy,
    num_modes,
    Nt,
    *optional,
):
    """Build Cornell's normalized multimode temporal super-Gaussian."""

    number_of_optional_arguments = len(optional)
    if number_of_optional_arguments > 4:
        raise ValueError("It takes only at most 4 optional inputs")

    mode_count = _dimension(num_modes)
    point_count = _dimension(Nt)
    frequency_shift = ("ifft", 0)
    coefficients = np.ones((1, mode_count))
    optional_arguments = [frequency_shift, coefficients, 0, 1]
    optional_arguments[:number_of_optional_arguments] = optional
    frequency_shift, coefficients, time_center, gaussian_exponent = (
        optional_arguments
    )

    coefficients = _coefficients_array(coefficients)
    if coefficients.shape[1] == 1:
        coefficients = coefficients.T
    coefficients = coefficients / np.sqrt(
        _matlab_sum(np.abs(coefficients) ** 2)
    )

    tfwhm = np.asarray(tfwhm)
    time_window = np.asarray(time_window)
    total_energy = np.asarray(total_energy)
    raw_point_count = np.asarray(Nt)
    time_center = np.asarray(time_center)
    gaussian_exponent = np.asarray(gaussian_exponent)

    t0 = tfwhm / (2 * np.sqrt(np.log(2)))
    dt = time_window / raw_point_count
    time_indices = np.arange(
        -np.floor(point_count / 2),
        np.floor((point_count - 1) / 2) + 1,
    )
    time = (time_indices * dt).reshape(point_count, 1)
    gexpo = 2 * gaussian_exponent
    amplitude = np.emath.sqrt(
        total_energy / (t0 * np.sqrt(np.pi)) * 1e3
    )
    numerator = _matlab_power(time - time_center, gexpo)
    denominator = 2 * _matlab_power(t0, gexpo)
    time_profile = amplitude * real_exponential(-numerator / denominator)

    transform_type = _cell_text(frequency_shift[0])
    frequency = frequency_shift[1]
    if transform_type == "ifft":
        if np.any(np.asarray(frequency) != 0):
            time_profile = rounding.product(
                time_profile, rounding.phasor(-(2 * np.pi * frequency) * time)
            )
    elif transform_type == "fft":
        if np.any(np.asarray(frequency) != 0):
            time_profile = rounding.product(
                time_profile, rounding.phasor((2 * np.pi * frequency) * time)
            )
    else:
        raise ValueError(
            "The type of the Fourier transform can only be 'ifft' or 'fft'."
        )

    field = _real_if_real(rounding.product(coefficients, time_profile))
    return {"fields": field, "dt": dt}


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def build_MMspectralGaussian(
    ffwhm,
    time_window,
    total_energy,
    num_modes,
    Nt,
    *optional,
):
    """Build Cornell's normalized spectrally super-Gaussian pulse."""

    number_of_optional_arguments = len(optional)
    if number_of_optional_arguments > 4:
        raise ValueError("It takes only at most 4 optional inputs")

    mode_count = _dimension(num_modes)
    point_count = _dimension(Nt)
    frequency_shift = ("ifft", 0)
    coefficients = np.ones((1, mode_count))
    optional_arguments = [frequency_shift, coefficients, 0, 1]
    optional_arguments[:number_of_optional_arguments] = optional
    frequency_shift, coefficients, center, gaussian_exponent = (
        optional_arguments
    )

    coefficients = _coefficients_array(coefficients)
    if coefficients.shape[1] == 1:
        coefficients = coefficients.T
    coefficients = coefficients / np.sqrt(
        _matlab_sum(np.abs(coefficients) ** 2)
    )

    ffwhm = np.asarray(ffwhm)
    time_window = np.asarray(time_window)
    total_energy = np.asarray(total_energy)
    raw_point_count = np.asarray(Nt)
    gaussian_exponent = np.asarray(gaussian_exponent)

    f0 = ffwhm / (2 * np.sqrt(np.log(2)))
    dt = time_window / raw_point_count
    frequency_indices = np.arange(
        -np.floor(point_count / 2),
        np.floor((point_count - 1) / 2) + 1,
    )
    frequency = (frequency_indices / time_window).reshape(point_count, 1)
    gexpo = 2 * gaussian_exponent
    shifted_frequency = frequency - frequency_shift[1]
    numerator = _matlab_power(shifted_frequency, gexpo)
    denominator = 2 * _matlab_power(f0, gexpo)
    frequency_profile = np.fft.ifftshift(
        real_exponential(-numerator / denominator), axes=0
    )
    centered_real_profile = (
        not np.iscomplexobj(frequency_profile)
        and np.all(np.asarray(frequency_shift[1]) == 0)
    )

    transform_type = _cell_text(frequency_shift[0])
    if transform_type == "ifft":
        time_profile = fft(frequency_profile)
    elif transform_type == "fft":
        time_profile = ifft(frequency_profile)
    else:
        raise ValueError(
            "The type of the Fourier transform can only be 'ifft' or 'fft'."
        )

    maximum_index = int(np.argmax(rounding.magnitude(time_profile), axis=0).item())
    shift = (
        np.floor(point_count / 2)
        - maximum_index
        + _matlab_round_scalar(center)
    )
    time_profile = np.roll(time_profile, int(shift), axis=0)
    if centered_real_profile and not np.all(np.isfinite(time_profile)):
        time_profile = np.real(time_profile)
    time_profile = _real_if_real(time_profile)
    energy_denominator = _matlab_sum(rounding.power(time_profile)) * dt / 1e3
    time_profile = _real_if_real(
        _real_complex_multiply(np.emath.sqrt(total_energy / energy_denominator), time_profile)
    )
    field = _real_if_real(_real_complex_multiply(coefficients, time_profile))
    return {"fields": field, "dt": dt}


def build_MMparabolic(
    tfwhm,
    time_window,
    total_energy,
    num_modes,
    Nt,
    *optional,
):
    """Build Cornell's oversampled, smoothed parabolic pulse."""

    number_of_optional_arguments = len(optional)
    if number_of_optional_arguments > 4:
        raise ValueError("It takes only at most 3 optional inputs")

    mode_count = _dimension(num_modes)
    initial_point_count = _dimension(Nt)
    frequency_shift = ("ifft", 0)
    coefficients = np.ones((1, mode_count))
    optional_arguments = [frequency_shift, coefficients, 0]
    optional_arguments[:number_of_optional_arguments] = optional
    frequency_shift, coefficients, time_center = optional_arguments[:3]

    coefficients = _coefficients_array(coefficients)
    if coefficients.shape[1] == 1:
        coefficients = coefficients.T
    coefficients = coefficients / np.sqrt(
        _matlab_sum(np.abs(coefficients) ** 2)
    )

    upsampling_factor = 4
    point_count = initial_point_count * upsampling_factor
    tfwhm = np.asarray(tfwhm)
    time_window = np.asarray(time_window)
    total_energy = np.asarray(total_energy)
    time_center = np.asarray(time_center)

    C = tfwhm / np.sqrt(2)
    B = total_energy * 1e3 / ((4 / 3) * C)
    A = B / _matlab_power(C, 2)
    dt = time_window / point_count
    time_indices = np.arange(
        -np.floor(point_count / 2),
        np.floor((point_count - 1) / 2) + 1,
    )
    time = (time_indices * dt).reshape(point_count, 1)

    radicand = B - A * (time - time_center) ** 2
    time_profile = np.emath.sqrt(radicand)
    outside = (time < time_center - C) | (time > time_center + C)
    time_profile[outside] = 0
    time_profile = _real_if_real(time_profile)

    time_profile = _smooth_moving_average(
        time_profile / _matlab_max_value(time_profile),
        upsampling_factor * 3,
    )
    integrated_power = np.array(
        [rounding.trapz(time[:, 0], rounding.power(time_profile[:, 0]))]
    ) / 1e3
    time_profile = (
        time_profile
        / np.emath.sqrt(integrated_power)
        * np.emath.sqrt(total_energy)
    )

    transform_type = _cell_text(frequency_shift[0])
    frequency = frequency_shift[1]
    if transform_type == "ifft":
        if np.any(np.asarray(frequency) != 0):
            time_profile = time_profile * np.exp(
                -1j * (2 * np.pi * frequency) * time
            )
    elif transform_type == "fft":
        if np.any(np.asarray(frequency) != 0):
            time_profile = time_profile * np.exp(
                1j * (2 * np.pi * frequency) * time
            )
    else:
        raise ValueError(
            "The type of the Fourier transform can only be 'ifft' or 'fft'."
        )

    if (
        np.all(np.asarray(frequency) == 0)
        and not np.iscomplexobj(total_energy)
        and np.all(total_energy >= 0)
    ):
        time_profile = np.real(time_profile)
    field = coefficients * time_profile
    decimated = _real_if_real(field.ravel(order="F")[::upsampling_factor])
    # Indexing keeps a column a column; a matrix gives one row of all modes.
    one_mode = field.ndim == 2 and field.shape[1] == 1
    decimated = decimated.reshape((-1, 1) if one_mode else (1, -1))
    return {"fields": decimated, "dt": dt * upsampling_factor}


def _matlab_length(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return 1
    return max(array.shape) if array.shape else 1


def _change_to_row(value):
    array = _coefficients_array(value)
    if array.shape[0] != 1 and array.shape[1] == 1:
        return array.T
    return array


def _check_soliton_mode_count(value, num_modes):
    length = _matlab_length(value)
    raw_mode_count = np.asarray(num_modes).item()
    if length != 1 and length != raw_mode_count:
        raise ValueError(
            'Please check the input arguments. They need to match with "num_modes".'
        )


def _soliton_repetition_count(num_modes):
    scalar = np.asarray(num_modes).item()
    integer = int(scalar)
    if integer != scalar:
        raise ValueError(f"conversion of {scalar} to integer failed")
    return max(integer, 0)


def build_MMsoliton(
    tfwhm,
    beta2,
    fiiii,
    lambda0,
    time_window,
    num_modes,
    Nt,
    *optional,
):
    """Build Cornell's per-mode fundamental or higher-order soliton."""

    number_of_optional_arguments = len(optional)
    if number_of_optional_arguments > 4:
        raise ValueError("It takes only at most 4 optional inputs")

    frequency_shift = ("ifft", 0)
    optional_arguments = [frequency_shift, 1, 0, 2.3e-20]
    optional_arguments[:number_of_optional_arguments] = optional
    frequency_shift, soliton_order, center, nonlinear_index = (
        optional_arguments
    )

    for value in (
        tfwhm,
        beta2,
        fiiii,
        lambda0,
        soliton_order,
        frequency_shift[1],
        center,
        nonlinear_index,
    ):
        _check_soliton_mode_count(value, num_modes)

    tfwhm = _change_to_row(tfwhm)
    beta2 = _change_to_row(beta2)
    fiiii = _change_to_row(fiiii)
    lambda0 = _change_to_row(lambda0)
    soliton_order = _change_to_row(soliton_order)
    center = _change_to_row(center)
    nonlinear_index = _change_to_row(nonlinear_index)

    point_count = _dimension(Nt)
    raw_point_count = np.asarray(Nt)
    t0 = tfwhm / (math.acosh(1 / (1 / math.sqrt(2))) * 2)
    dt = np.asarray(time_window) / raw_point_count
    time_indices = np.arange(
        -np.floor(point_count / 2),
        np.floor((point_count - 1) / 2) + 1,
    )
    time = (time_indices * dt).reshape(point_count, 1)

    dispersion_length = _matlab_power(t0, 2) / np.abs(beta2)
    light_speed = 299792458
    shifted_frequency = np.asarray(frequency_shift[1])
    shifted_wavelength = light_speed / (
        light_speed / lambda0 + shifted_frequency * 1e12
    )
    gamma = nonlinear_index * 2 * np.pi / shifted_wavelength * fiiii
    peak_power = np.abs(_matlab_power(soliton_order, 2) / gamma / dispersion_length)
    fields = np.emath.sqrt(peak_power) * (1 / _cosh((time - center) / t0))

    if fields.shape[1] == 1:
        fields = np.tile(fields, (1, _soliton_repetition_count(num_modes)))

    transform_type = _cell_text(frequency_shift[0])
    real_zero_shift = (
        not np.iscomplexobj(fields)
        and np.all(np.asarray(shifted_frequency) == 0)
    )
    if transform_type == "ifft":
        fields = fields * np.exp(
            -1j * (2 * np.pi * shifted_frequency) * time
        )
    elif transform_type == "fft":
        fields = fields * np.exp(
            1j * (2 * np.pi * shifted_frequency) * time
        )
    else:
        raise ValueError(
            "The type of the Fourier transform can only be 'ifft' or 'fft'."
        )
    if real_zero_shift:
        fields = np.real(fields)

    return {"fields": _real_if_real(fields), "dt": dt}


def _matlab_transform(values, transform):
    array = np.asarray(values)
    axis = next(
        (index for index, size in enumerate(array.shape) if size != 1),
        0,
    )
    if axis == 0 and array.dtype in (np.dtype("float64"), np.dtype("complex128")):
        return {np.fft.fft: fft, np.fft.ifft: ifft}[transform](array)
    return transform(array, axis=axis)


def _matlab_unit_trapz(values):
    array = np.asarray(values)
    axis = next(
        (index for index, size in enumerate(array.shape) if size != 1),
        0,
    )
    first = [slice(None)] * array.ndim
    second = list(first)
    first[axis], second[axis] = slice(None, -1), slice(1, None)
    pairs = array[tuple(first)] + array[tuple(second)]
    return np.expand_dims(0.5 * total(pairs, axis), axis=axis)


def _octave_uniform_matrix(rows, columns):
    values = np.fromiter(
        (random.random() for _ in range(rows * columns)),
        dtype=np.float64,
        count=rows * columns,
    )
    return values.reshape((rows, columns), order="F")


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def build_noisy_MMgaussian(
    tfwhm,
    tfwhm_noise,
    time_window,
    pulse_energy,
    noise_energy,
    num_modes,
    Nt,
    *optional,
):
    """Build Cornell's randomly phased, filtered multimode Gaussian pulse."""

    if optional:
        noise_resolution = optional[0]
        gaussian_optional = list(optional[1:])
    else:
        noise_resolution = 0.005
        gaussian_optional = []

    if np.asarray(noise_energy).item() == 0:
        raise ValueError(
            '"Noise energy" can\'t be zero in this function. Please use '
            '"build_MMgaussian" for pure gaussian pulses.'
        )

    mode_count = _dimension(num_modes)
    point_count = _dimension(Nt)
    frequency_shift = ("ifft", 0)
    coefficients = np.ones((1, mode_count))
    coefficients = coefficients / np.sqrt(
        _matlab_sum(np.abs(coefficients) ** 2)
    )
    optional_arguments = [frequency_shift, coefficients, 0, 1]
    for index, value in enumerate(gaussian_optional):
        if index < len(optional_arguments):
            optional_arguments[index] = value
        else:
            optional_arguments.append(value)
    frequency_shift, coefficients, center, _ = optional_arguments[:4]

    coefficients = _coefficients_array(coefficients)
    if coefficients.shape[1] == 1:
        coefficients = coefficients.T

    pulse_gaussian = build_MMgaussian(
        tfwhm,
        time_window,
        pulse_energy,
        num_modes,
        Nt,
        *gaussian_optional,
    )
    dt = pulse_gaussian["dt"]

    if bool(np.asarray(np.isinf(tfwhm_noise)).item()):
        noise_region = np.array(1.0)
    else:
        noise_region_pulse = build_MMgaussian(
            tfwhm_noise,
            time_window,
            pulse_energy,
            1,
            Nt,
            frequency_shift,
            1,
            center,
            1,
        )
        noise_region = noise_region_pulse["fields"] / _matlab_max_value(
            noise_region_pulse["fields"]
        )

    noise_resolution_pulse = build_MMgaussian(
        np.asarray(time_window) * np.asarray(noise_resolution),
        time_window,
        pulse_energy,
        1,
        Nt,
        frequency_shift,
        1,
        center,
        1,
    )
    modal_noise_energy = np.asarray(noise_energy) * coefficients**2
    uniform = _octave_uniform_matrix(point_count, mode_count)
    noise = rounding.phasor(uniform * 2 * np.pi)

    decay_region_pulse = build_MMgaussian(
        np.asarray(tfwhm) * 2,
        time_window,
        pulse_energy,
        1,
        Nt,
        frequency_shift,
        1,
        center,
        3,
    )
    decay_region = 1 - decay_region_pulse["fields"] / _matlab_max_value(
        decay_region_pulse["fields"]
    )
    noise = _real_if_real(noise * decay_region)
    noise = np.fft.fftshift(
        _matlab_transform(
            rounding.product(
                _matlab_transform(noise, np.fft.ifft),
                _matlab_transform(
                    noise_resolution_pulse["fields"], np.fft.ifft
                ),
            ),
            np.fft.fft,
        ),
        axes=0,
    ) * noise_region
    noise = _real_if_real(noise)
    current_noise_energy = (
        _matlab_unit_trapz(rounding.power(noise)) * dt / 1e3
    )
    noise_normalization = np.emath.sqrt(
        modal_noise_energy / current_noise_energy
    )
    noise = _real_if_real(_real_complex_multiply(noise_normalization, noise))

    fields = pulse_gaussian["fields"] + noise
    octave_real_nonfinite_path = (
        np.all(coefficients == 0)
        or np.all(np.isinf(np.asarray(noise_resolution)))
        or point_count == 1
    )
    if octave_real_nonfinite_path and np.all(np.isnan(np.real(fields))):
        fields = np.real(fields)
    return {"fields": fields, "dt": dt}


__all__ = [
    "build_MMgaussian",
    "build_MMparabolic",
    "build_MMsoliton",
    "build_MMspectralGaussian",
    "build_noisy_MMgaussian",
]
