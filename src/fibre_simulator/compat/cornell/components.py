"""Literal ports of Cornell spatial filters and saturable absorbers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import _octave_rounding as rounding
from ._late_arithmetic import total
from ._octave_elementwise import real_exponential, real_power, stored
from ._step_arithmetic import total as ordered_total


def _field_history(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1, 1)
    if array.ndim == 1:
        return array.reshape(array.shape[0], 1, 1)
    if array.ndim == 2:
        return array[:, :, np.newaxis]
    if array.ndim == 3:
        return array
    return array.reshape(array.shape[0], array.shape[1], -1, order="F")


def _power(fields):
    """``abs(fields).^2``, by the C library as in Octave; NumPy for single precision."""
    if fields.dtype in (np.dtype("float32"), np.dtype("complex64")):
        return np.abs(fields) ** 2
    return rounding.power(fields)


def _matlab_sqrt(value):
    return np.emath.sqrt(value)


def _text(value):
    scalar = np.asarray(value).item()
    if isinstance(scalar, bytes):
        return scalar.decode()
    return str(scalar)


def saturable_absorber_action_simple(input, saturation_power, moddepth):
    """Apply Cornell's total-power exponential saturable absorber."""

    if not isinstance(input, Mapping):
        raise TypeError('"input" must be a structure with "dt" and "fields".')
    input_field = _field_history(input["fields"])[:, :, -1]
    powers = total(_power(input_field), 1)
    exponential = real_exponential(-powers / saturation_power)
    trans_fields = input_field * _matlab_sqrt(1 - moddepth * exponential)
    reflect_fields = input_field * _matlab_sqrt(moddepth * exponential)
    output = {
        "fields": stored(trans_fields), "reflect_fields": stored(reflect_fields)
    }
    if "dt" in input:
        output["dt"] = input["dt"]
    return output


def saturable_absorber_action_NPE(input, M1, M2, P1, P2):
    """Apply Cornell's nonlinear-polarization-evolution transmission."""

    if not isinstance(input, Mapping):
        raise TypeError('"input" must be a structure with "dt" and "fields".')
    input_fields = _field_history(input["fields"])[:, :, -1]
    powers = _power(input_fields)
    phase = 2 * np.pi * (powers - P1) / P2
    factor = M1 + M2 * (1 - (rounding.cos if phase.dtype == np.float64 else np.cos)(phase))
    output_fields = input_fields * _matlab_sqrt(factor)
    output = {"fields": stored(output_fields)}
    if "dt" in input:
        output["dt"] = input["dt"]
    return output


def spatial_filter_moderesolved(input, filter_matrix):
    """Apply a precomputed modal filter to the last saved field."""

    matrix = np.asarray(filter_matrix)
    if isinstance(input, Mapping):
        output = dict(input)
        fields = _field_history(input["fields"])[:, :, -1]
        output["fields"] = stored((matrix @ fields.T).T)
        return output
    fields = _field_history(input)[:, :, -1]
    return stored(matrix @ fields)


def calc_filter_matrix(
    mode_profiles,
    x,
    spatial_hwhm,
    offcenter,
    filter_type,
):
    """Build Cornell's unweighted bilinear modal filter matrix."""

    profiles = np.asarray(mode_profiles)
    if profiles.ndim == 2:
        profiles = profiles[:, :, np.newaxis]
    number_of_modes = profiles.shape[2]
    # Octave adds in order; NumPy adds by pairs.
    norms = np.sqrt(ordered_total(ordered_total(_power(profiles), 0), 0))
    profiles = profiles / norms

    coordinates = np.asarray(x).reshape(-1, order="F")
    X, Y = np.meshgrid(coordinates, coordinates)
    center = np.asarray(offcenter).reshape(-1, order="F")
    kind = _text(filter_type)
    if kind == "Gaussian":
        spatial_w0 = spatial_hwhm / (2 * np.sqrt(np.log(2)))
        filter_profile = np.exp(
            -((X - center[0]) ** 2 + (Y - center[1]) ** 2)
            / (2 * spatial_w0**2)
        )
    elif kind == "pinhole":
        radius = np.sqrt(
            (X - center[0]) ** 2 + (Y - center[1]) ** 2
        )
        filter_profile = radius < spatial_hwhm
    else:
        raise UnboundLocalError(
            "local variable 'filter_profile' referenced before assignment"
        )

    dtype = np.result_type(profiles.dtype, filter_profile.dtype)
    filter_matrix = np.empty(
        (number_of_modes, number_of_modes), dtype=dtype
    )
    for first_mode in range(number_of_modes):
        for second_mode in range(number_of_modes):
            product = (
                profiles[:, :, first_mode]
                * profiles[:, :, second_mode]
                * filter_profile
            )
            filter_matrix[first_mode, second_mode] = ordered_total(
                ordered_total(product, 0), 0
            )
    return stored(filter_matrix)


__all__ = [
    "calc_filter_matrix",
    "saturable_absorber_action_NPE",
    "saturable_absorber_action_simple",
    "spatial_filter_moderesolved",
]
