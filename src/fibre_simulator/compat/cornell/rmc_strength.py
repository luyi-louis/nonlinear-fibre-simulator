"""CPU coupling-strength matrix faithful to Cornell's Octave profile."""

from __future__ import annotations

import numpy as np

from .algorithm_noise import _normal_array


def _scalar(value):
    return np.asarray(value).item()


def _dimension(value):
    scalar = _scalar(value)
    integer = int(scalar)
    if integer != scalar or integer < 0:
        raise ValueError("dimensions must be non-negative integers")
    return integer


def _octave_overlap(mode_profiles, dx):
    profiles = np.asarray(mode_profiles)
    product = (
        profiles[:, :, :, np.newaxis]
        * np.conj(profiles[:, :, np.newaxis, :])
    )
    # Octave 8.4 treats sum(A, [1, 2]) as sum(A, 1), unlike MATLAB.
    summed = np.sum(product**2, axis=0, keepdims=True)
    return np.transpose(summed, (2, 3, 0, 1)) * np.asarray(dx) ** 4


def _base_strength(fiber, sim, mode_profiles):
    wave_number = 2 * np.pi / np.asarray(sim["rmc"]["lambda0"])
    betas = np.asarray(fiber["betas"])
    effective_index = np.mean(betas[0, :]) / wave_number
    variance = _octave_overlap(
        mode_profiles["mode_profiles"], mode_profiles["dx"]
    )
    return (
        wave_number
        / 2
        / effective_index
        * np.abs(np.asarray(sim["rmc"]["varn"]))
        * np.emath.sqrt(variance)
    )


def _polarization_mask(mode_count):
    first = np.zeros(mode_count)
    second = np.zeros(mode_count)
    first[0::2] = 1
    second[1::2] = 1
    mask = np.outer(first, first) + np.outer(second, second)
    np.fill_diagonal(mask, 0)
    for mode in range(0, mode_count, 2):
        mask[mode, mode + 1] = 1
        mask[mode + 1, mode] = 1
    return mask


def rmc_std_Q(fiber, sim, num_modes, mode_profiles):
    """Calculate Cornell's scalar or polarization-expanded RMC strength."""

    mode_count = _dimension(num_modes)
    scalar = bool(_scalar(sim["scalar"]))
    spatial_count_value = mode_count if scalar else mode_count / 2

    strength = None
    if "MM_folder" in fiber:
        strength = _base_strength(fiber, sim, mode_profiles)

    if scalar:
        if strength is None:
            result = np.zeros((mode_count**2, mode_count**2))
        elif strength.shape[2:] == (1, 1):
            result = strength[:, :, 0, 0].copy()
        else:
            raise ValueError(
                "Octave 8.4 transpose not defined for N-D objects after "
                "sum(A, [1, 2])"
            )
    else:
        spatial_count = int(spatial_count_value)
        if spatial_count != spatial_count_value:
            raise ValueError(
                f"conversion of {spatial_count_value} to integer failed"
            )
        if strength is None:
            raise ValueError("stdQ is undefined without fiber.MM_folder")

        base = strength[:, :, 0, 0]
        result = np.repeat(np.repeat(base, 2, axis=0), 2, axis=1)
        polarized_scale = np.asarray(
            sim["rmc"]["stdQ_polarizedmode"]
        )
        random_blocks = polarized_scale * _normal_array(
            (2, 2, spatial_count)
        )
        polarized = np.zeros((mode_count, mode_count), dtype=random_blocks.dtype)
        for mode in range(spatial_count):
            start = 2 * mode
            polarized[start : start + 2, start : start + 2] = (
                random_blocks[:, :, mode]
            )
        nonzero = polarized != 0
        result[nonzero] = polarized[nonzero]

    np.fill_diagonal(result, 0)
    if not scalar:
        result = result * _polarization_mask(mode_count)
    result = (result + result.conj().T) / 2
    if np.iscomplexobj(result) and not np.any(result.imag):
        return result.real  # Octave stores such a matrix as real
    return result


__all__ = ["rmc_std_Q"]
