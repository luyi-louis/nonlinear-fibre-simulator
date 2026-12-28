"""Literal CPU ports of Cornell MMTools BuildFiber profile helpers."""

from __future__ import annotations

import numpy as np


def _scalar(value, name):
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f'"{name}" must contain exactly one scalar')
    return array.reshape(-1)[0]


def _dimension(value):
    scalar = _scalar(value, "Nx")
    if np.iscomplexobj(scalar):
        if scalar.imag != 0:
            raise ValueError("Nx dimension must be a real integer")
        scalar = scalar.real
    if not np.isfinite(scalar) or scalar != np.floor(scalar):
        raise ValueError("Nx dimension must be a finite integer")
    return max(0, int(scalar))


def _indices(values):
    if isinstance(values, np.ndarray):
        items = list(values.reshape(-1, order="F"))
    else:
        try:
            items = list(values)
        except TypeError as exception:
            raise ValueError('"n" must contain exactly three indices') from exception
    if len(items) != 3:
        raise ValueError('"n" must contain exactly three indices')
    return tuple(_scalar(item, "n") for item in items)


def _axis_dtype(Nx):
    dtype = np.asarray(Nx).dtype
    if dtype == np.dtype(np.float32):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _grid(Nx, spatial_window):
    count = _dimension(Nx)
    with np.errstate(all="ignore"):
        dx = np.asarray(spatial_window) / np.asarray(Nx)
    scalar_dx = _scalar(dx, "dx")
    axis = np.arange(
        -count / 2,
        count / 2,
        dtype=_axis_dtype(Nx),
    )
    with np.errstate(all="ignore"):
        axis = axis * scalar_dx
    x = axis.reshape(1, -1)
    X, Y = np.meshgrid(axis, axis)
    return x, np.asarray(dx).reshape(()), X, Y


def _square(value):
    return np.square(np.asarray(value))


def _epsilon_dtype(n_clad, *assigned):
    base = np.asarray(n_clad).dtype
    if any(np.iscomplexobj(value) for value in (n_clad, *assigned)):
        if base == np.dtype(np.float32) or base == np.dtype(np.complex64):
            return np.dtype(np.complex64)
        return np.dtype(np.complex128)
    return base


def _matlab_power(base, exponent):
    base_array = np.asarray(base)
    exponent_scalar = _scalar(exponent, "alpha")
    if np.iscomplexobj(base_array) or np.iscomplexobj(exponent_scalar):
        dtype = np.result_type(base_array.dtype, np.asarray(exponent_scalar).dtype)
        with np.errstate(all="ignore"):
            return np.power(base_array.astype(dtype), exponent_scalar)
    is_integer = np.isfinite(exponent_scalar) and (
        exponent_scalar == np.floor(exponent_scalar)
    )
    if not is_integer and np.any(base_array < 0):
        complex_dtype = (
            np.complex64
            if base_array.dtype == np.dtype(np.float32)
            else np.complex128
        )
        with np.errstate(all="ignore"):
            return np.power(base_array.astype(complex_dtype), exponent_scalar)
    with np.errstate(all="ignore"):
        return np.power(base_array, exponent_scalar)


def _matlab_maximum(left, right):
    left_array, right_array = np.broadcast_arrays(
        np.asarray(left), np.asarray(right)
    )
    if not (np.iscomplexobj(left_array) or np.iscomplexobj(right_array)):
        return np.fmax(left_array, right_array)

    dtype = np.result_type(left_array.dtype, right_array.dtype)
    left_array = left_array.astype(dtype, copy=False)
    right_array = right_array.astype(dtype, copy=False)
    left_magnitude = np.abs(left_array)
    right_magnitude = np.abs(right_array)
    choose_right = right_magnitude > left_magnitude
    equal_magnitude = right_magnitude == left_magnitude
    choose_right |= equal_magnitude & (
        np.angle(right_array) > np.angle(left_array)
    )
    choose_right |= np.isnan(right_magnitude)
    choose_right &= ~np.isnan(left_magnitude) | np.isnan(right_magnitude)
    return np.where(choose_right, right_array, left_array)


def _symmetrize(epsilon):
    epsilon = (epsilon + np.flipud(epsilon)) / 2
    epsilon = (epsilon + np.fliplr(epsilon)) / 2
    return epsilon


def build_step(Nx, spatial_window, core_radius, clad_radius, n):
    """Build Cornell's symmetrized three-region step-index profile."""

    n_core, n_clad, n_coat = _indices(n)
    x, dx, X, Y = _grid(Nx, spatial_window)
    core_value = _square(n_core)
    clad_value = _square(n_clad)
    coat_value = _square(n_coat)
    dtype = _epsilon_dtype(n_clad, n_core, n_coat)
    epsilon = np.full(X.shape, clad_value, dtype=dtype)
    with np.errstate(all="ignore"):
        radius_squared = X**2 + Y**2
        epsilon[radius_squared <= np.asarray(core_radius) ** 2] = core_value
        epsilon[np.sqrt(radius_squared) > np.asarray(clad_radius)] = coat_value
    return _symmetrize(epsilon), x.copy(), dx.copy()


def build_GRIN(Nx, spatial_window, core_radius, clad_radius, n, alpha):
    """Build Cornell's symmetrized three-region graded-index profile."""

    n_core, n_clad, n_coat = _indices(n)
    x, dx, X, Y = _grid(Nx, spatial_window)
    with np.errstate(all="ignore"):
        radius = np.sqrt(X**2 + Y**2)
        radial_power = _matlab_power(
            radius / np.asarray(core_radius), alpha
        )
        graded_index = n_core - (n_core - n_clad) * radial_power
        epsilon = _matlab_maximum(n_clad, graded_index) ** 2
    dtype = _epsilon_dtype(n_clad, n_core, n_coat)
    if np.iscomplexobj(epsilon) and not np.issubdtype(dtype, np.complexfloating):
        dtype = epsilon.dtype
    epsilon = np.asarray(epsilon, dtype=dtype)
    epsilon[radius > np.asarray(clad_radius)] = _square(n_coat)
    return _symmetrize(epsilon), x.copy(), dx.copy()


__all__ = ["build_GRIN", "build_step"]
