"""Effective Cornell dispersion and random-mode-coupling matrix."""

from __future__ import annotations

from collections.abc import Mapping
import copy

import numpy as np
from scipy.linalg import expm

from .algorithm_gain import betas_expansion_including_polarization_modes
from .dispersion import calc_D_op


_TOO_MANY_IDENTIFIER = "calc_effective_rmc_matrix:TooManyInputs"
_TOO_MANY_MESSAGE = "It takes only at most 1 optional input"


class _TooManyInputsError(ValueError):
    identifier = _TOO_MANY_IDENTIFIER


def _matrix(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _scalar(value):
    return np.asarray(value).item()


def _real_if_real(values):
    """Octave drops an imaginary part only when it is exactly zero everywhere."""

    if np.iscomplexobj(values) and not np.any(values.imag):
        return values.real
    return values


def calc_effective_rmc_matrix(fiber, sim, Nt, dt, rmc_matrices, *fields):
    """Combine one sampled dispersion matrix with ordered RMC pages."""

    if len(fields) > 1:
        raise _TooManyInputsError(_TOO_MANY_MESSAGE)
    if not isinstance(fiber, Mapping):
        raise TypeError('"fiber" must be a structure mapping.')
    if not isinstance(sim, Mapping):
        raise TypeError('"sim" must be a structure mapping.')

    field = np.empty((0, 0), dtype=float) if not fields else fields[0]
    fiber_work = copy.deepcopy(dict(fiber))
    sim_work = copy.deepcopy(dict(sim))
    point_count = _scalar(Nt)
    lower = -np.floor(point_count / 2)
    upper = np.floor((point_count - 1) / 2)
    frequency = (
        np.arange(lower, upper + 1, dtype=float).reshape(-1, 1)
        / np.asarray(Nt)
        / np.asarray(dt)
        + sim_work["f0"]
    )
    with np.errstate(divide="warn", invalid="warn"):
        wavelength = 299792458e-12 / frequency
    candidates = np.flatnonzero(
        wavelength.reshape(-1, order="F") >= sim_work["rmc"]["lambda0"]
    )
    if candidates.size == 0:
        raise IndexError("no wavelength sample satisfies the RMC reference")
    index = int(candidates[-1]) + 1
    if index > np.floor(point_count / 2):
        index = index - int(np.floor(point_count / 2))
    else:
        index = index + int(np.ceil(point_count / 2))

    spatial_modes = _matrix(fiber_work["betas"]).shape[1]
    scalar = _scalar(sim_work["scalar"])
    number_of_modes = spatial_modes * (scalar + int(not bool(scalar)) * 2)
    expanded_fiber = betas_expansion_including_polarization_modes(
        sim_work, fiber_work, number_of_modes
    )
    omega = 2 * np.pi * np.fft.ifftshift(
        frequency - sim_work["f0"], axes=0
    )
    dispersion, _ = calc_D_op(
        expanded_fiber, sim_work, Nt, dt, omega, field
    )
    sampled_dispersion = 1j * np.imag(dispersion[index - 1, :])
    diagonal = np.diag(np.asarray(sampled_dispersion).reshape(-1))

    pages = np.asarray(rmc_matrices)
    if pages.ndim == 2:
        pages = pages[:, :, np.newaxis]
    linear = diagonal[:, :, np.newaxis] + pages
    if linear.shape[0] > 1 and not np.all(np.isfinite(linear)):
        raise ValueError("the dispersion or coupling matrix is not finite")
    single_precision = linear.dtype in (
        np.dtype("float32"),
        np.dtype("complex64"),
    )
    identity_dtype = np.float32 if single_precision else np.float64
    result = np.eye(diagonal.shape[0], dtype=identity_dtype)
    for page in range(pages.shape[2]):
        factor = _real_if_real(expm(linear[:, :, page] * sim_work["dz"]))
        product = factor * result if result.size == 1 else factor @ result
        result = _real_if_real(product)
    return result


__all__ = ["calc_effective_rmc_matrix"]
