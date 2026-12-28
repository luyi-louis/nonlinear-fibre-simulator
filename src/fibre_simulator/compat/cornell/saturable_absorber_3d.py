"""Literal CPU port of Cornell's spatial-temporal saturable absorber."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from ._octave_elementwise import stored
from .components import _field_history
from .spatial import decompose_into_modes
from .spatial_helpers import recompose_into_space


def _memory_control(Nt, Nx):
    """Return the zero-based time blocks of the source's CPU branch."""
    memory_limit = 30 * 2**30
    mem_complex_number = 4 * 2
    # The source multiplies by four, so its single-block branch is unreachable.
    num_parts_matrix = math.ceil(mem_complex_number * Nt * Nx**2 / memory_limit) * 4
    num_each_split = Nt // num_parts_matrix
    if num_each_split == 0:
        # Kept as in the source: fewer time points than blocks cannot be split.
        raise ValueError("conversion of nan to integer failed")
    return [np.arange(start, min(start + num_each_split, Nt)) for start in range(0, Nt, num_each_split)]


def saturable_absorber_action_3d(
    input, saturation_power, moddepth, mode_profiles, dx, Aeff, use_gpu, cuda_dir_path,
):
    """Apply the absorber in space, then project both fields back on the modes."""
    if not isinstance(input, Mapping):
        raise TypeError('"input" must be a structure with "dt" and "fields".')
    if bool(np.asarray(use_gpu).item()):
        raise NotImplementedError("Cornell CUDA saturable absorption is outside the CPU profile")
    input_fields = _field_history(input["fields"])[:, :, -1]
    saturation_power, moddepth, dx, Aeff = (
        np.asarray(value).item() for value in (saturation_power, moddepth, dx, Aeff))
    mode_profiles = np.asarray(mode_profiles)
    if mode_profiles.ndim == 2:
        mode_profiles = mode_profiles[:, :, None]

    Nt, num_modes = input_fields.shape
    trans_fields = np.zeros((Nt, num_modes), dtype=complex)
    reflect_fields = np.zeros((Nt, num_modes), dtype=complex)
    norms = np.sqrt(np.sum(np.abs(mode_profiles) ** 2, axis=(0, 1), keepdims=True)) * dx
    normalized = mode_profiles / norms

    for part in _memory_control(Nt, mode_profiles.shape[0]):
        full_field = recompose_into_space(False, normalized, input_fields[part], "")
        absorption = moddepth * np.exp(-np.abs(full_field) ** 2 / (saturation_power / Aeff))
        transmitted = full_field * np.emath.sqrt(1 - absorption)
        reflected = full_field * np.emath.sqrt(absorption)
        trans_fields[part] = decompose_into_modes(False, normalized, transmitted, dx, "")
        reflect_fields[part] = decompose_into_modes(False, normalized, reflected, dx, "")

    output = {
        "fields": stored(trans_fields), "reflect_fields": stored(reflect_fields)
    }
    if "dt" in input:
        output["dt"] = input["dt"]
    return output


__all__ = ["saturable_absorber_action_3d"]
