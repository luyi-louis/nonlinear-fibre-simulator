"""Literal NumPy port of Cornell BuildFiber's D4-sigma beam metric."""

from __future__ import annotations

import numpy as np


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _numeric_dtype(array):
    dtype = np.asarray(array).dtype
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return dtype
    if np.issubdtype(dtype, np.complexfloating):
        return np.dtype(np.complex128)
    return np.dtype(np.float64)


def _real_dtype(array):
    dtype = _numeric_dtype(array)
    if dtype == np.dtype(np.complex64):
        return np.dtype(np.float32)
    if dtype == np.dtype(np.complex128):
        return np.dtype(np.float64)
    return dtype


def _sum_sum(array):
    first = np.sum(array, axis=0, keepdims=True)
    return np.sum(first, axis=1, keepdims=True)


def _octave_real_if_possible(value):
    array = np.asarray(value)
    if np.iscomplexobj(array) and np.all(array.imag == 0):
        return array.real.copy()
    return array


def _real_complex_multiply(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if np.iscomplexobj(left) == np.iscomplexobj(right):
        return np.multiply(left, right)
    complex_array, real_array = (
        (left, right) if np.iscomplexobj(left) else (right, left)
    )
    dtype = np.result_type(complex_array.dtype, real_array.dtype)
    real = np.multiply(complex_array.real, real_array)
    imaginary = np.multiply(complex_array.imag, real_array)
    output = np.empty(np.broadcast_shapes(real.shape, imaginary.shape), dtype=dtype)
    output.real = real
    output.imag = imaginary
    return output


def _uses_complex_order(left, right):
    for value in (left, right):
        array = np.asarray(value)
        if np.iscomplexobj(array) and np.any(array.imag != 0):
            return True
    return False


def _octave_compare(left, right, relation):
    left, right = np.broadcast_arrays(np.asarray(left), np.asarray(right))
    if not _uses_complex_order(left, right):
        return relation(left.real, right.real)
    left_magnitude = np.abs(left)
    right_magnitude = np.abs(right)
    magnitude_result = relation(left_magnitude, right_magnitude)
    equal_magnitude = left_magnitude == right_magnitude
    phase_result = relation(np.angle(left), np.angle(right))
    return magnitude_result | (equal_magnitude & phase_result)


def _octave_less(left, right):
    return _octave_compare(left, right, np.less)


def _octave_greater(left, right):
    return _octave_compare(left, right, np.greater)


def _octave_max(array):
    values = np.asarray(array).reshape(-1, order="F")
    if values.size == 0:
        return np.asarray([], dtype=values.dtype)
    valid = ~np.isnan(np.abs(values))
    if not np.any(valid):
        return values[0]
    candidates = values[valid]
    maximum = candidates[0]
    for candidate in candidates[1:]:
        if bool(_octave_greater(candidate, maximum)):
            maximum = candidate
    return maximum


def _moments(image, x, y):
    total = _sum_sum(image)
    with np.errstate(all="ignore"):
        x_center = _octave_real_if_possible(
            np.divide(_sum_sum(_real_complex_multiply(x, image)), total)
        )
        y_center = _octave_real_if_possible(
            np.divide(_sum_sum(_real_complex_multiply(y, image)), total)
        )
        x_offset = _octave_real_if_possible(np.subtract(x, x_center))
        y_offset = _octave_real_if_possible(np.subtract(y, y_center))
        x_second = _octave_real_if_possible(
            np.divide(
                _sum_sum(
                    _real_complex_multiply(np.power(x_offset, 2), image)
                ),
                total,
            )
        )
        y_second = _octave_real_if_possible(
            np.divide(
                _sum_sum(
                    _real_complex_multiply(np.power(y_offset, 2), image)
                ),
                total,
            )
        )
        factor = np.asarray(4, dtype=_numeric_dtype(image))
        diameter_x = _octave_real_if_possible(
            factor * np.emath.sqrt(x_second)
        )
        diameter_y = _octave_real_if_possible(
            factor * np.emath.sqrt(y_second)
        )
    return diameter_x, diameter_y, x_center, y_center


def calcMFD(image, threshold):
    """Return Cornell's iterative D4-sigma diameters and cleaned image."""

    source = _matlab_array(image)
    threshold_value = _matlab_array(threshold).copy()
    rows = source.shape[0]
    columns = int(np.prod(source.shape[1:], dtype=int))
    coordinate_dtype = _real_dtype(source)
    x = (
        np.arange(columns, dtype=coordinate_dtype)
        - np.asarray(columns / 2, dtype=coordinate_dtype)
    ).reshape(1, columns)
    y = (
        np.arange(rows, dtype=coordinate_dtype)
        - np.asarray(rows / 2, dtype=coordinate_dtype)
    ).reshape(rows, 1)

    diameter_x, diameter_y, _, _ = _moments(source, x, y)
    while True:
        clean_image = source.copy()
        clean_image[_octave_less(clean_image, threshold_value)] = 0
        (
            next_diameter_x,
            next_diameter_y,
            x_center,
            y_center,
        ) = _moments(clean_image, x, y)
        threshold_dtype = _numeric_dtype(threshold_value)
        with np.errstate(all="ignore"):
            threshold_value = threshold_value * np.asarray(
                1.1, dtype=threshold_dtype
            )
            ratio_x = np.divide(next_diameter_x, diameter_x)
            stop = bool(_octave_greater(ratio_x, 0.98))
            if not stop:
                ratio_y = np.divide(next_diameter_y, diameter_y)
                stop = bool(_octave_greater(ratio_y, 0.98))
            if not stop:
                stop = bool(
                    _octave_greater(threshold_value, _octave_max(source))
                )
        diameter_x = next_diameter_x
        diameter_y = next_diameter_y
        if stop:
            break

    return (
        np.asarray(diameter_x).copy(),
        np.asarray(diameter_y).copy(),
        clean_image.copy(),
        np.asarray(_octave_real_if_possible(x - x_center)).copy(),
        np.asarray(_octave_real_if_possible(y - y_center)).copy(),
    )


__all__ = ["calcMFD"]
