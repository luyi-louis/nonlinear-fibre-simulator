"""Literal CPU ports of Cornell MMTools spatial helper functions."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _spline2(values, coordinates, extrapolation=None):
    values = np.asarray(values)
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError("interp2: Z must be a 2-D non-scalar matrix")

    y = np.arange(1, values.shape[0] + 1, dtype=float)
    x = np.arange(1, values.shape[1] + 1, dtype=float)
    query = np.asarray(coordinates, dtype=float)
    if not np.isfinite(query).all():
        raise ValueError("interp2: XI, YI must have uniform spacing")
    along_x = _octave_spline_axis(values, x, query, axis=1)
    interpolated = _octave_spline_axis(along_x, y, query, axis=0)

    if extrapolation is not None:
        outside_y = (query < y[0]) | (query > y[-1])
        outside_x = (query < x[0]) | (query > x[-1])
        outside = outside_y[:, np.newaxis] | outside_x[np.newaxis, :]
        interpolated[outside] = extrapolation
    return interpolated


def _octave_spline_axis(values, coordinates, query, axis):
    values = np.asarray(values)
    moved = np.moveaxis(values, axis, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    output = np.empty(
        (rows.shape[0], query.size),
        dtype=np.result_type(values.dtype, np.float64),
    )
    for row, destination in zip(rows, output):
        row = row.copy()
        missing = np.isnan(row)
        if missing.any():
            available = ~missing
            if np.count_nonzero(available) < 2:
                raise ValueError("spline: requires at least two finite points")
            row[missing] = CubicSpline(
                coordinates[available], row[available]
            )(coordinates[missing])
        if np.isinf(row).any():
            destination[...] = np.nan
        else:
            destination[...] = CubicSpline(coordinates, row)(query)
    shaped = output.reshape(moved.shape[:-1] + (query.size,))
    return np.moveaxis(shaped, -1, axis)


def _assign_like_matlab(destination, index, values):
    if destination.dtype.kind in "iu":
        limits = np.iinfo(destination.dtype)
        values = np.clip(np.rint(values), limits.min, limits.max)
    destination[:, :, index] = values


def recompose_into_space(
    use_gpu,
    normalized_mode_space_profiles_xym,
    mode_time_profiles_tm,
    cuda_dir_path,
):
    """Combine modal time profiles and spatial profiles on the CPU."""

    if bool(np.asarray(use_gpu).item()):
        raise NotImplementedError(
            "Cornell CUDA spatial recomposition is outside the CPU profile"
        )

    profiles = _matlab_array(normalized_mode_space_profiles_xym)
    if profiles.ndim == 2:
        profiles = profiles[:, :, np.newaxis]
    time_profiles = _matlab_array(mode_time_profiles_tm)
    number_of_modes = profiles.shape[2]
    spatial_points = profiles.shape[0]
    temporal_points = time_profiles.shape[0]

    profiles_mxy = np.transpose(profiles, (2, 0, 1))
    profile_matrix = np.reshape(
        profiles_mxy,
        (number_of_modes, spatial_points**2),
        order="F",
    )
    full_field = time_profiles @ profile_matrix
    return np.asfortranarray(
        np.reshape(
            full_field,
            (temporal_points, spatial_points, spatial_points),
            order="F",
        )
    )


def spatial_field_resizing(spatial_field, ratio):
    """Resize each spatial mode with Cornell's historical spline grids."""

    field = _matlab_array(spatial_field)
    if field.ndim == 2:
        field = field[:, :, np.newaxis]
        squeeze_mode = True
    else:
        squeeze_mode = False
    spatial_points = field.shape[0]
    number_of_modes = field.shape[2]
    resized = field.copy()
    scalar_ratio = np.asarray(ratio).item()

    for index in range(number_of_modes):
        if scalar_ratio > 1:
            crop_points = int(np.floor(spatial_points / scalar_ratio))
            crop_start = int(np.floor((spatial_points - crop_points) / 2))
            if crop_start < 1:
                raise IndexError(
                    "subscripts must be either integers 1 to (2^63)-1"
                )
            crop_stop = crop_start + crop_points - 1
            matlab_indices = np.arange(crop_start, crop_stop + 1)
            python_indices = matlab_indices - 1
            cropped = field[
                np.ix_(python_indices, python_indices, [index])
            ][:, :, 0]
            coordinates = np.linspace(1, crop_points, spatial_points)
            values = _spline2(cropped, coordinates)
        elif scalar_ratio < 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                enlarged_points = np.divide(
                    np.asarray(spatial_points, dtype=float), scalar_ratio
                )
                coordinate_start = -np.floor(
                    (enlarged_points - spatial_points) / 2
                )
                coordinates = np.linspace(
                    coordinate_start,
                    coordinate_start + enlarged_points,
                    spatial_points,
                )
            values = _spline2(
                field[:, :, index], coordinates, extrapolation=0
            )
        else:
            continue
        _assign_like_matlab(resized, index, values)

    if squeeze_mode:
        return resized[:, :, 0]
    return resized


__all__ = ["recompose_into_space", "spatial_field_resizing"]
