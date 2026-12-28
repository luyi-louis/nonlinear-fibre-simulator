"""Faithful executable subset of Cornell's transform-limited helper."""

from __future__ import annotations

import math

import numpy as np


_FINDPEAKS_BOUNDARY = (
    "the three-argument path requires MATLAB-compatible findpeaks; "
    "Octave signal 1.4.5 has an incompatible API"
)


def _first_non_singleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1),
        0,
    )


def _matlab_transform(array, transform):
    return transform(array, axis=_first_non_singleton_axis(array))


def _build_unused_insert_index(point_count, insert_points):
    count = (insert_points + 1) * (point_count - 1) + 1
    if np.isnan(count):
        raise ValueError("conversion of nan to integer failed")
    if np.isposinf(count):
        raise MemoryError(
            "out of memory or dimension too large for index type"
        )
    if np.isneginf(count) or count <= 0:
        raise ValueError("linspace point count must be positive")
    first = np.linspace(1, point_count, int(np.floor(count)))
    if insert_points >= 1:
        tail_indices = np.arange(1, np.floor(insert_points) + 1)
        tail = point_count + tail_indices / (insert_points + 1)
    else:
        tail = np.empty(0)
    return np.concatenate((first, tail))


def _padding_rows(point_count, insert_points):
    value = point_count * insert_points
    if np.isnan(value):
        raise ValueError("conversion of nan to integer failed")
    if np.isinf(value):
        raise MemoryError(
            "out of memory or dimension too large for index type"
        )
    if value < 0:
        return 0
    integer = int(value)
    if integer != value:
        raise ValueError(f"conversion of {value} to integer failed")
    return integer


def _insert_frequency_zeros(field, insert_points):
    original_shape = field.shape
    point_count = original_shape[0]
    frequency = _matlab_transform(field, np.fft.ifft)
    frequency_2d = frequency.reshape(point_count, -1, order="F")
    split = math.ceil(point_count / 2)
    padding = np.zeros((_padding_rows(point_count, insert_points), 1))
    try:
        expanded_frequency = np.concatenate(
            (frequency_2d[:split], padding, frequency_2d[split:]),
            axis=0,
        )
    except ValueError as exception:
        raise ValueError("cat: dimension mismatch") from exception
    expanded_field = _matlab_transform(expanded_frequency, np.fft.fft)

    expanded_count_value = point_count * (insert_points + 1)
    expanded_count = int(expanded_count_value)
    if expanded_count != expanded_count_value:
        raise ValueError(
            f"conversion of {expanded_count_value} to integer failed"
        )
    target_shape = (expanded_count,) + original_shape[1:]
    try:
        return expanded_field.reshape(target_shape, order="F")
    except ValueError as exception:
        source_rows = expanded_field.shape[0]
        raise ValueError(
            f"reshape: can't reshape {source_rows}x1 array to "
            f"{expanded_count}x1 array"
        ) from exception


def _is_circular_even(array, axis):
    indices = (-np.arange(array.shape[axis])) % array.shape[axis]
    return np.array_equal(array, np.take(array, indices, axis=axis))


def _transform_limited(field):
    shifted = np.fft.ifftshift(field, axes=0)
    frequency = _matlab_transform(shifted, np.fft.ifft)
    magnitude = np.abs(np.fft.fftshift(frequency, axes=0))
    final_input = np.fft.ifftshift(magnitude, axes=0)
    transform_axis = _first_non_singleton_axis(final_input)
    output = np.fft.fft(final_input, axis=transform_axis)
    if _is_circular_even(final_input, transform_axis):
        output = np.real(output)
    return np.fft.fftshift(output, axes=0)


def calc_transform_limited(input_field, *optional):
    """Remove spectral phase for Cornell's one- and two-argument paths.

    The ``(field, insert_points, t)`` duration path is deliberately unavailable
    because this environment has no MATLAB-compatible ``findpeaks`` oracle.
    """

    if len(optional) > 2:
        raise ValueError("calc_transform_limited accepts at most 3 inputs")
    if len(optional) == 2:
        raise NotImplementedError(_FINDPEAKS_BOUNDARY)
    insert_points = 0 if not optional else np.asarray(optional[0]).item()
    field = np.asarray(input_field)
    point_count = field.shape[0]

    _build_unused_insert_index(point_count, insert_points)
    if insert_points != 0:
        field = _insert_frequency_zeros(field, insert_points)
    return _transform_limited(field)


__all__ = ["calc_transform_limited"]
