"""Faithful CPU port of Cornell's pulse stretching/dechirping recovery."""

from __future__ import annotations

import numpy as np

from .diagnostics import calc_RMS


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


def _matlab_fft(values, inverse=False):
    array = _matlab_array(values)
    axis = _first_nonsingleton_axis(array)
    if array.shape[axis] == 0:
        return array.copy()
    transform = np.fft.ifft if inverse else np.fft.fft
    result = transform(array, axis=axis)
    if array.dtype in (np.dtype("float32"), np.dtype("complex64")):
        result = result.astype(np.complex64)
    return result


def _matlab_maximum(values):
    array = _matlab_array(values)
    if array.size == 0:
        return array.copy()
    axis = _first_nonsingleton_axis(array)
    return np.max(array, axis=axis, keepdims=True)


def _matlab_argmax(values):
    array = _matlab_array(values)
    if array.size == 0:
        return np.empty((0,), dtype=np.float64)
    axis = _first_nonsingleton_axis(array)
    return np.argmax(array, axis=axis, keepdims=True) + 1


def _matlab_round(values):
    array = np.asarray(values)
    return np.sign(array) * np.floor(np.abs(array) + 0.5)


def _circshift_first(values, shift):
    array = _matlab_array(values)
    displacement = np.asarray(shift)
    if array.size == 0:
        return array.copy()
    if displacement.size != 1:
        raise ValueError(
            "circshift: N must be a scalar when DIM is also specified"
        )
    scalar = displacement.item()
    if not np.isfinite(scalar) or scalar != np.fix(scalar):
        raise ValueError("circshift: all values of N must be integers")
    return np.roll(array, int(scalar), axis=0)


def _matlab_length(values):
    array = _matlab_array(values)
    if array.size == 0:
        return 0
    return max(array.shape)


def _threshold_copy(values, divisor):
    array = _matlab_array(values).copy()
    maximum = _matlab_maximum(np.abs(array))
    array[np.abs(array) < maximum / divisor] = 0
    return array


def _show_result(time, field):
    import matplotlib.pyplot as plt

    time_array = _matlab_array(time)
    intensity = np.abs(_matlab_array(field)) ** 2
    intensity_plot = intensity.copy()
    maximum = _matlab_maximum(intensity)
    intensity_plot[intensity < maximum / 100] = 0
    nonzero = np.flatnonzero(intensity_plot.reshape(-1, order="F"))
    left = int(nonzero[0]) + 1
    right = int(nonzero[-1]) + 1
    center = np.floor((left + right) / 2)
    span = np.floor((right - left) / 2) * 2
    left = max(1, int(np.floor(center - span)))
    right = min(_matlab_length(time_array), int(np.ceil(center + span)))
    selection = slice(left - 1, right)

    figure = plt.figure(num="recovered pulse")
    axes = figure.add_subplot(1, 1, 1)
    axes.plot(
        np.asarray(time_array[selection]).reshape(-1, order="F") * 1e3,
        np.asarray(intensity[selection]).reshape(-1, order="F"),
        linewidth=2,
    )
    axes.set_xlim(
        np.min(time_array[selection]) * 1e3,
        np.max(time_array[selection]) * 1e3,
    )
    axes.set_xlabel("Time (fs)")
    axes.set_ylabel("Power (W)")
    axes.set_title("Recovered pulse")
    axes.tick_params(labelsize=14)


def pulse_recover_stretching_dechirping(field0, recover_info, *optional):
    """Undo Cornell stretcher/compressor factors, then recenter the pulse."""

    optional_arguments = [False, []]
    optional_arguments.extend(optional[2:])
    optional_arguments[: min(len(optional), 2)] = optional[:2]
    verbose, time = optional_arguments[:2]

    original = _matlab_array(field0)
    temporal_factor = _matlab_array(recover_info[0])
    spectral_factor = _matlab_array(recover_info[1])

    with np.errstate(all="ignore"):
        field = original * temporal_factor
        field_w = np.fft.fftshift(_matlab_fft(field, inverse=True), axes=0)
        field_w = field_w * spectral_factor
        field = _matlab_fft(np.fft.ifftshift(field_w, axes=0)) / temporal_factor
        if np.iscomplexobj(field) and not np.any(field.imag):
            field = field.real  # the only case where Octave stores real values

        original_for_center = _threshold_copy(original, 3)
        pulse_center0 = _matlab_argmax(np.abs(original_for_center) ** 2)
        pulse_center = _matlab_argmax(np.abs(field) ** 2)
        index_shift = _matlab_round(pulse_center - pulse_center0)
        field = _circshift_first(field, -index_shift)
        if np.iscomplexobj(field):
            field = field.astype(np.complex128)
        else:
            field = field.astype(np.float64)

        recovered_for_center = _threshold_copy(field, 3)
        point_count = _matlab_length(original)
        sample_indices = np.arange(1, point_count + 1, dtype=np.float64).reshape(
            -1, 1
        )
        _, pulse_center0 = calc_RMS(
            sample_indices, np.abs(original_for_center) ** 2
        )
        _, pulse_center = calc_RMS(
            sample_indices, np.abs(recovered_for_center) ** 2
        )
        index_shift = _matlab_round(pulse_center - pulse_center0)
        field = _circshift_first(field, -index_shift)

    if bool(np.asarray(verbose).item()) and len(optional) == 2:
        _show_result(time, field)
    return field


__all__ = ["pulse_recover_stretching_dechirping"]
