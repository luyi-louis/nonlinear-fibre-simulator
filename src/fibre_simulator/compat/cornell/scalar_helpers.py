"""Literal CPU ports of three Cornell MMTools propagation helpers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _at_least_three_dimensions(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.shape[0], 1)
    if array.ndim == 2:
        return array[:, :, np.newaxis]
    if array.ndim == 3:
        return array
    return array.reshape(
        array.shape[0], array.shape[1], -1, order="F"
    )


def _matlab_eps(value):
    scalar = np.asarray(value).item()
    return np.spacing(np.abs(scalar))


def _matlab_max(values, axis):
    values = np.asarray(values)
    if not np.iscomplexobj(values):
        return np.max(values, axis=axis, keepdims=True)

    magnitudes = np.abs(values)
    maximum = np.max(magnitudes, axis=axis, keepdims=True)
    candidates = magnitudes == maximum
    phases = np.where(candidates, np.angle(values), -np.inf)
    indices = np.argmax(phases, axis=axis, keepdims=True)
    return np.take_along_axis(values, indices, axis=axis)


def add_nonlinear_phase(field, n2, f0, Aeff, L):
    """Add the narrowband self-phase modulation used by Cornell MMTools."""

    c = 299792458
    omega0 = 2 * np.pi * f0
    gamma = n2 * omega0 / c / Aeff
    nonlinear_phase = gamma * np.abs(field) ** 2 * L
    return field * np.exp(1j * nonlinear_phase)


def accumulated_dispersion(betas, L):
    """Accumulate only the historical third beta row over fibre segments."""

    betas = np.asarray(betas)
    if betas.ndim == 0:
        betas = betas.reshape(1, 1, 1)
    elif betas.ndim == 1:
        betas = betas.reshape(betas.shape[0], 1, 1)
    elif betas.ndim == 2:
        betas = betas[:, :, np.newaxis]
    elif betas.ndim > 3:
        betas = betas.reshape(
            betas.shape[0], betas.shape[1], -1, order="F"
        )
    if betas.shape[0] < 3:
        raise IndexError("index 3 exceeds the first beta dimension")

    lengths = np.asarray(L)
    if lengths.ndim == 0:
        lengths = lengths.reshape(1, 1, 1)
    elif lengths.ndim == 1:
        lengths = lengths.reshape(1, lengths.shape[0], 1)
    elif lengths.ndim == 2:
        lengths = lengths[:, :, np.newaxis]
    elif lengths.ndim > 3:
        raise ValueError("L has more than three dimensions")
    lengths = np.transpose(lengths, (0, 2, 1))
    return np.sum(betas[2:3, :, :] * lengths, axis=2)


def accumulated_nonlinear_phase(L0, Aeff, f0, field, z):
    """Reproduce Cornell's segmented peak nonlinear-phase diagnostic."""

    field_is_mapping = isinstance(field, Mapping)
    if field_is_mapping:
        field_names = list(field)
        first_field = _at_least_three_dimensions(field[field_names[0]])
    else:
        first_field = _at_least_three_dimensions(field)

    number_of_time_points = first_field.shape[0]
    number_of_modes = first_field.shape[1]
    effective_area = _at_least_three_dimensions(Aeff)
    number_of_spatial_modes = effective_area.shape[1]

    lengths = np.asarray(L0)
    number_of_segments = max(lengths.shape) if lengths.ndim else 1
    lengths = lengths.reshape(-1, order="F")

    half_mode_areas = number_of_spatial_modes == number_of_modes / 2
    if half_mode_areas:
        effective_area = np.repeat(effective_area, 2, axis=1)
    elif number_of_spatial_modes != number_of_modes:
        raise ValueError("Check the number of modes of Aeff.")

    positions = np.asarray(z).reshape(-1, order="F")
    save_number = positions.size
    each_save_number = np.zeros(number_of_segments, dtype=int)
    first_epsilon = _matlab_eps(lengths[0])
    each_save_number[0] = np.sum(
        positions <= lengths[0] + first_epsilon
    )
    extended_indices = [
        np.zeros(each_save_number[0], dtype=np.intp)
    ]
    for index in range(1, number_of_segments):
        each_save_number[index] = np.sum(
            (positions > lengths[index - 1])
            & (positions <= lengths[index] + first_epsilon)
        )
        extended_indices.append(
            np.full(each_save_number[index], index, dtype=np.intp)
        )
    if extended_indices:
        area_indices = np.concatenate(extended_indices)
    else:
        area_indices = np.empty(0, dtype=np.intp)
    effective_area = effective_area[:, :, area_indices]

    if field_is_mapping:
        complex_output = any(
            np.iscomplexobj(np.asarray(field[name])) for name in field_names
        )
        dtype = np.complex128 if complex_output else np.float64
        last_field = np.zeros(
            (number_of_time_points, number_of_modes, save_number),
            dtype=dtype,
        )
        first_count = each_save_number[0]
        last_field[:, :, :first_count] = first_field
        offset = first_count
        for index in range(1, number_of_segments):
            count = each_save_number[index]
            segment = _at_least_three_dimensions(field[field_names[index]])
            last_field[:, :, offset : offset + count] = segment[:, :, 1:]
            offset += count
        field_array = last_field
    else:
        field_array = first_field

    c = 2.99792458e-4
    w0 = 2 * np.pi * f0
    n2 = 2.3e-20
    nonlinear_constant = n2 * w0 / c

    intensity = np.abs(field_array) ** 2 / effective_area
    if half_mode_areas:
        intensity = (
            intensity[:, 0:number_of_modes:2, :]
            + intensity[:, 1:number_of_modes:2, :]
        )

    nonlinear_phase = nonlinear_constant * np.trapz(
        intensity, positions, axis=2
    )
    nonlinear_phase = nonlinear_phase[:, :, np.newaxis]
    maximum_axis = next(
        (axis for axis, size in enumerate(nonlinear_phase.shape) if size != 1),
        0,
    )
    result = _matlab_max(nonlinear_phase, maximum_axis)
    return result[:, :, 0]


__all__ = [
    "accumulated_dispersion",
    "accumulated_nonlinear_phase",
    "add_nonlinear_phase",
]
