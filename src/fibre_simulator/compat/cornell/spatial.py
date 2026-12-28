"""Literal CPU spatial helpers from Cornell MMTools."""

from __future__ import annotations

import numpy as np


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def decompose_into_modes(
    use_gpu,
    normalized_mode_space_profiles_xym,
    full_field_txy,
    dx,
    cuda_dir_path,
):
    """Project a full field through Cornell's nonconjugated CPU formula."""

    if bool(np.asarray(use_gpu).item()):
        raise NotImplementedError(
            "Cornell CUDA modal decomposition is outside the CPU profile"
        )

    profiles = _matlab_array(normalized_mode_space_profiles_xym)
    if profiles.ndim == 2:
        profiles = profiles[:, :, np.newaxis]
    field = _matlab_array(full_field_txy)
    number_of_modes = profiles.shape[2]
    spatial_points = profiles.shape[0]
    temporal_points = field.shape[0]

    profiles_mxy = np.transpose(profiles, (2, 0, 1))
    field_matrix = np.reshape(
        field, (temporal_points, spatial_points**2), order="F"
    )
    profile_matrix = np.reshape(
        profiles_mxy,
        (number_of_modes, spatial_points**2),
        order="F",
    )
    return field_matrix @ profile_matrix.T * np.asarray(dx) ** 2


__all__ = ["decompose_into_modes"]
