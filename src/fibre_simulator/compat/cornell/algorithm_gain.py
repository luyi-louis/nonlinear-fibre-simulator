"""Literal ports of Cornell MMTools gain and mode-count helpers."""

from __future__ import annotations

from collections.abc import Mapping
import copy

import numpy as np

from ._octave_elementwise import real_exponential, real_power


_NUM_MODES_IDENTIFIER = "GMMNLSE_propagate:NumModesError"
_ROW_BETAS_MESSAGE = (
    '"betas" of each mode should be be in the form of "column vector".\n'
    "The number of spatial modes of betas and SR tensors should be the same."
)
_BETAS_MESSAGE = (
    "The number of spatial modes of betas and SR tensors should be the same."
)
_FIELDS_MESSAGE = (
    "The number of modes of fields doesn't match those of betas and SR tensors.\n"
    "If not scalar fields, num_modes(field)=2*num_spatial_modes(SR,betas)."
)


class _NumModesError(ValueError):
    identifier = _NUM_MODES_IDENTIFIER


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _scalar(value):
    return np.asarray(value).item()


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise TypeError(f'"{name}" must be a structure mapping.')
    return value


def _copied_mapping(value):
    return copy.deepcopy(dict(value))


def _matlab_dimension(value):
    scalar = _scalar(value)
    if isinstance(scalar, complex):
        if scalar.imag != 0:
            raise ValueError("conversion of complex dimension to integer")
        scalar = scalar.real
    if not np.isfinite(scalar) or scalar != np.floor(scalar):
        raise ValueError("dimensions must be finite nonnegative integers")
    return max(0, int(scalar))


def gaussian_gain(fiber, sim, Omega):
    """Compute Cornell's Gaussian gain profile on the CPU."""

    fiber = _mapping(fiber, "fiber")
    sim = _mapping(sim, "sim")
    gain = np.empty((0, 0), dtype=np.float64)
    saturation_parameter = np.empty((0, 0), dtype=np.float64)
    if _scalar(sim["gain_model"]) == 1:
        if np.asarray(sim["midx"]).size == 1:
            saturation_parameter = copy.deepcopy(fiber["saturation_energy"])
        else:
            saturation_parameter = copy.deepcopy(
                fiber["saturation_intensity"]
            )
        if bool(_scalar(sim["gpu_yes"])):
            raise NotImplementedError(
                "Cornell Gaussian-gain GPU arrays are outside the CPU profile"
            )

        light_speed = 2.99792458e-4
        center_frequency = np.asarray(sim["f0"])
        gain_fwhm = np.asarray(fiber["gain_fwhm"])
        w_fwhm = (
            2
            * np.pi
            * center_frequency**2
            / light_speed
            * gain_fwhm
        )
        w_0 = w_fwhm / (2 * np.sqrt(np.log(2)))
        gain_coefficient = np.asarray(fiber["gain_coeff"])
        frequencies = _matlab_array(Omega)
        # The C library's power serves real doubles only.
        squared_width = (
            real_power(w_0, 2) if w_0.dtype == np.float64 else w_0**2
        )
        with np.errstate(all="ignore"):
            gain = gain_coefficient / 2 * real_exponential(
                -(frequencies**2) / squared_width
            )

        if bool(_scalar(sim["gpu_yes"])):
            raise NotImplementedError(
                "Cornell Gaussian-gain GPU arrays are outside the CPU profile"
            )
    return np.asarray(gain), np.asarray(saturation_parameter).copy()


def betas_expansion_including_polarization_modes(sim, fiber, num_modes):
    """Duplicate spatial beta columns when polarization modes are requested."""

    sim = _mapping(sim, "sim")
    fiber = _mapping(fiber, "fiber")
    input_betas = _matlab_array(fiber["betas"])
    number_of_beta_modes = input_betas.shape[1]

    if not bool(_scalar(sim["scalar"])):
        output_mode_count = _matlab_dimension(num_modes)
        output_dtype = (
            np.complex128 if np.iscomplexobj(input_betas) else np.float64
        )
        betas = np.zeros(
            (input_betas.shape[0], output_mode_count), dtype=output_dtype
        )
        if number_of_beta_modes == _scalar(num_modes) / 2:
            betas[:, 1:output_mode_count:2] = _matlab_array(fiber["betas"])
            betas[:, 0:output_mode_count:2] = _matlab_array(fiber["betas"])
            output = _copied_mapping(fiber)
            output["betas"] = betas
            return output
    return _copied_mapping(fiber)


def check_nummodes(sim, fiber, fields):
    """Validate consistency between SR, beta, and field mode counts."""

    sim = _mapping(sim, "sim")
    fiber = _mapping(fiber, "fiber")
    number_of_spatial_modes = _matlab_array(fiber["SR"]).shape[0]

    if bool(_scalar(sim["scalar"])):
        number_of_spatial_beta_modes = _matlab_array(
            fiber["betas"]
        ).shape[1]
    else:
        number_of_beta_modes = _matlab_array(fiber["betas"]).shape[1]
        if number_of_beta_modes == number_of_spatial_modes:
            number_of_spatial_beta_modes = number_of_beta_modes
        else:
            number_of_spatial_beta_modes = number_of_beta_modes / 2

    if number_of_spatial_beta_modes != number_of_spatial_modes:
        if _matlab_array(fiber["betas"]).shape[0] == 1:
            raise _NumModesError(_ROW_BETAS_MESSAGE)
        raise _NumModesError(_BETAS_MESSAGE)

    number_of_field_modes = _matlab_array(fields).shape[1]
    field_modes_mismatched = False
    if bool(_scalar(sim["scalar"])):
        if number_of_field_modes != number_of_spatial_modes:
            field_modes_mismatched = True
    elif number_of_field_modes != 2 * number_of_spatial_modes:
        field_modes_mismatched = True
    if field_modes_mismatched:
        raise _NumModesError(_FIELDS_MESSAGE)


__all__ = [
    "gaussian_gain",
    "betas_expansion_including_polarization_modes",
    "check_nummodes",
]
