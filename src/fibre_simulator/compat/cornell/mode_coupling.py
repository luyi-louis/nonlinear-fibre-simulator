"""Literal modal-basis coupling helper from Cornell MMTools."""

from __future__ import annotations

import numpy as np

from . import _octave_rounding as rounding
from ._step_arithmetic import total


def _profiles_3d(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1, 1)
    if array.ndim == 1:
        return array.reshape(array.size, 1, 1)
    if array.ndim == 2:
        return array[:, :, np.newaxis]
    return array


def _axis_vector(value):
    return np.asarray(value).reshape(-1, order="F")


def _interp2(source_axis, values, target_axis):
    """Octave's bilinear ``interp2`` on one axis for x and y: same operations."""

    source = _axis_vector(source_axis)
    target = _axis_vector(target_axis)
    values = np.asarray(values)
    if source.size < 2 or values.shape != (source.size, source.size):
        raise ValueError("interp2: the axes must match the dimensions of the values")
    if np.all(np.diff(source) < 0):
        source, values = source[::-1], values[::-1, ::-1]
    elif not np.all(np.diff(source) > 0):
        raise ValueError("interp2: the axis must be strictly monotonic")
    place = np.clip(np.searchsorted(source, target, side="right") - 1, 0, source.size - 2)
    scaled = (target - source[place]) / np.diff(source)[place]
    along_x, along_y = scaled[None, :], scaled[:, None]
    corner = values[:-1, :-1]
    slope_x = values[:-1, 1:] - corner
    slope_y = values[1:, :-1] - corner
    twist = values[1:, 1:] - corner - slope_x - slope_y
    cell = np.ix_(place, place)
    result = (
        corner[cell] + slope_x[cell] * along_x + slope_y[cell] * along_y
        + twist[cell] * along_x * along_y
    )
    outside = (target < source[0]) | (target > source[-1]) | np.isnan(target)
    result[outside, :] = np.nan
    result[:, outside] = np.nan
    return result


def _sum_of_plane(values):
    """``sum(sum(values,1),2)``: Octave adds in order, NumPy by pairs."""

    return total(total(values, 0), 0)


def _octave_product_dtype(left, right):
    left_dtype = np.asarray(left).dtype
    right_dtype = np.asarray(right).dtype
    single = left_dtype in (np.dtype("float32"), np.dtype("complex64")) or (
        right_dtype in (np.dtype("float32"), np.dtype("complex64"))
    )
    if single:
        if left_dtype.kind == "c" or right_dtype.kind == "c":
            return np.dtype("complex64")
        return np.dtype("float32")
    return np.result_type(left_dtype, right_dtype)


def calc_mode_coupling_matrix(x1, mode_profiles1, x2, mode_profiles2):
    """Calculate Cornell's non-Hermitian overlap between two mode bases."""

    profiles1 = _profiles_3d(mode_profiles1)
    profiles2 = _profiles_3d(mode_profiles2)
    number_of_modes1 = profiles1.shape[2]
    number_of_modes2 = profiles2.shape[2]

    axis1 = _axis_vector(x1)
    axis2 = _axis_vector(x2)
    if np.max(axis1) > np.max(axis2):
        axis = axis1
    else:
        axis = axis2
    spatial_points = axis.size

    dtype1 = np.result_type(profiles1.dtype, np.float64)
    dtype2 = np.result_type(profiles2.dtype, np.float64)
    standard_profiles1 = np.zeros(
        (spatial_points, spatial_points, number_of_modes1), dtype=dtype1
    )
    standard_profiles2 = np.zeros(
        (spatial_points, spatial_points, number_of_modes2), dtype=dtype2
    )

    if np.max(axis1) > np.max(axis2):
        standard_profiles1 = profiles1
        for mode_index in range(number_of_modes2):
            standard_profiles2[:, :, mode_index] = _interp2(
                axis2, profiles2[:, :, mode_index], axis
            )
        standard_profiles2[np.isnan(standard_profiles2)] = 0
    else:
        standard_profiles2 = profiles2
        for mode_index in range(number_of_modes1):
            standard_profiles1[:, :, mode_index] = _interp2(
                axis1, profiles1[:, :, mode_index], axis
            )
        standard_profiles1[np.isnan(standard_profiles1)] = 0

    norms1 = np.sqrt(_sum_of_plane(rounding.power(standard_profiles1)))
    norms2 = np.sqrt(_sum_of_plane(rounding.power(standard_profiles2)))
    standard_profiles1 = standard_profiles1 / norms1
    standard_profiles2 = standard_profiles2 / norms2

    coupling_dtype = np.result_type(
        standard_profiles1.dtype, standard_profiles2.dtype, np.float64
    )
    coupling_matrix = np.zeros(
        (number_of_modes2, number_of_modes1), dtype=coupling_dtype
    )
    for mode_index1 in range(number_of_modes2):
        for mode_index2 in range(number_of_modes1):
            left = standard_profiles2[:, :, mode_index1]
            right = standard_profiles1[:, :, mode_index2]
            product_dtype = _octave_product_dtype(left, right)
            left = left.astype(product_dtype, copy=False)
            right = right.astype(product_dtype, copy=False)
            multiply = (
                rounding.product if product_dtype == np.complex128 else np.multiply
            )
            coupling_matrix[mode_index1, mode_index2] = _sum_of_plane(
                multiply(left, right)
            )
    return coupling_matrix


__all__ = ["calc_mode_coupling_matrix"]
