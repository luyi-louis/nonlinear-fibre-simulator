"""Literal ports of Cornell MMTools frequency and time-window helpers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.interpolate import PchipInterpolator


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _scalar_matrix(value):
    return np.asarray(value).reshape(1, 1)


def _first_nonsingleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1),
        0,
    )


def _integer_centered_grid(point_count, spacing):
    count = np.asarray(point_count).item()
    indices = np.arange(
        -np.floor(count / 2),
        np.floor((count - 1) / 2) + 1,
    )
    return (indices * np.asarray(spacing)).reshape(-1, 1)


def _pchip_with_zero_extrapolation(coordinates, values, targets):
    x = np.asarray(coordinates).reshape(-1, order="F")
    values = np.asarray(values)
    y = values.reshape(values.shape[0], -1, order="F")
    target = np.asarray(targets).reshape(-1, order="F")
    if x.size > 1 and x[0] > x[-1]:
        x = x[::-1]
        y = np.flip(y, axis=0)
    # The slopes divide by the wings of the pulse, which may be subnormal.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        interpolated = PchipInterpolator(
            x, y, axis=0, extrapolate=False
        )(target)
    outside = (target < np.min(x)) | (target > np.max(x))
    interpolated[outside, ...] = 0
    return interpolated


def find_tw_f0(frequency_range, Nf):
    """Return Cornell's centre-locked frequency and temporal windows."""

    frequencies = np.asarray(frequency_range).reshape(-1, order="F")
    point_count = np.asarray(Nf)
    arithmetic_dtype = np.result_type(frequencies.dtype, point_count.dtype)
    if arithmetic_dtype.kind not in "fc":
        arithmetic_dtype = np.dtype("float64")

    def cast(value):
        return np.asarray(value, dtype=arithmetic_dtype)

    one = cast(1)
    center_frequency = cast(cast(frequencies[1] + frequencies[0]) / 2)
    dt = cast(np.divide(one, cast(np.abs(frequencies[1] - frequencies[0]))))
    time_window = cast(point_count * dt)
    df = cast(np.divide(one, time_window))
    quotient = cast(np.divide(center_frequency, df))
    df = cast(np.divide(center_frequency, np.ceil(quotient)))
    time_window = cast(np.divide(one, df))
    dt = cast(np.divide(time_window, point_count))
    output_range = cast(center_frequency + cast(np.asarray(
        [
            np.floor((point_count.item() - 1) / 2),
            -np.floor(point_count.item() / 2),
        ]
    )) * df)
    return (
        _scalar_matrix(center_frequency),
        output_range.reshape(1, 2),
        _scalar_matrix(time_window),
        _scalar_matrix(dt),
    )


def redefine_field_time_window(
    input,
    initial_center_wavelength,
    final_center_wavelength,
    final_dt,
    final_Nt,
):
    """Reinterpolate a Cornell field after changing its temporal window."""

    if not isinstance(input, Mapping):
        raise TypeError('"input" must be a structure with "dt" and "fields".')
    fields = _matlab_array(input["fields"])
    initial_point_count = fields.shape[0]
    initial_dt = input["dt"]

    absolute_fields = np.abs(fields)
    phase_fields = np.unwrap(
        np.angle(fields), axis=_first_nonsingleton_axis(fields)
    )
    initial_t = _integer_centered_grid(initial_point_count, initial_dt)
    final_t = _integer_centered_grid(final_Nt, final_dt)
    absolute_fields = _pchip_with_zero_extrapolation(
        initial_t, absolute_fields, final_t
    )
    phase_fields = _pchip_with_zero_extrapolation(
        initial_t, phase_fields, final_t
    )

    light_speed = 299792458 * 1e-12
    carrier = 2 * np.pi * (
        np.divide(light_speed, final_center_wavelength)
        - np.divide(light_speed, initial_center_wavelength)
    )
    carrier_phase = final_t * carrier
    if absolute_fields.ndim > carrier_phase.ndim:
        carrier_phase = carrier_phase.reshape(
            carrier_phase.shape
            + (1,) * (absolute_fields.ndim - carrier_phase.ndim)
        )
    output_field = absolute_fields * np.exp(
        1j * (phase_fields + carrier_phase)
    )
    if not np.any(output_field.imag):
        output_field = output_field.real  # Octave stores such a field as real

    output = dict(input)
    output["fields"] = output_field
    output["dt"] = final_dt
    return output


__all__ = ["find_tw_f0", "redefine_field_time_window"]
