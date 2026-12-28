"""Port of Cornell MMTools' ``create_rmc_matrices``: files, strength, draws.

GPL-v3 lineage.  Contract: docs/contracts/cornell-random-matrices.md.
"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat

from .random_matrices import blkdiag_rand
from .rmc_strength import _polarization_mask


def _number(value):
    return np.asarray(value).item()


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _transverse_sum(array):
    """Sum over x, then over y, each in storage order like the source."""

    return np.sum(np.sum(array, axis=0), axis=0)


def _wavelength_label(lambda0):
    """Round half away from zero and saturate, as int16 does."""

    value = lambda0 * 1e10
    return int(min(max(np.floor(value + 0.5), -32768), 32767))


def _load_mode_profiles(fiber, sim):
    """Load, normalise, crop and downsample the mode profiles; return dx too."""

    modes = [int(mode) for mode in np.asarray(sim["midx"]).reshape(-1)]
    wavelength = _wavelength_label(_number(sim["rmc"]["lambda0"]))
    stored = [
        loadmat(f"{fiber['MM_folder']}mode{mode}wavelength{wavelength}.mat")
        for mode in modes
    ]
    x = stored[0]["x"].reshape(-1, order="F")
    profiles = np.stack([data["phi"] for data in stored], axis=2)
    if np.iscomplexobj(profiles):
        raise NotImplementedError(
            "complex mode profiles are outside the proven profile"
        )
    dx = abs(x[1] - x[0])
    norms = np.sqrt(_transverse_sum(np.abs(profiles) ** 2)) * dx
    profiles = profiles / norms

    # Only the columns holding light are looked at; the rows follow them.
    lit = np.sum(profiles**2, axis=2) > np.max(profiles**2) / 1e4
    columns = np.flatnonzero(np.any(lit, axis=0))
    first, last = columns[0] - 1, columns[-1] + 1
    if first < 0 or last >= x.size:
        raise IndexError(
            "index (0,_): out of bound; the mode reaches the edge of its window"
        )
    factor = int(_number(sim["rmc"]["downsampling_factor"]))
    core = np.arange(first, last + 1)[::factor]
    return profiles[np.ix_(core, core)], dx * factor


def _coupling_strength(fiber, sim, num_modes, profiles, dx, randn):
    """Overlap-based strength, summed over both transverse axes."""

    k0 = 2 * np.pi / _number(sim["rmc"]["lambda0"])
    neff = np.mean(np.asarray(fiber["betas"])[0, :]) / k0
    products = profiles[:, :, :, np.newaxis] * np.conj(
        profiles[:, :, np.newaxis, :]
    )
    variance = _transverse_sum(products**2) * dx**4
    strength = (
        k0 / 2 / neff * abs(_number(sim["rmc"]["varn"]))
        * np.emath.sqrt(variance)
    )
    scalar = _true(sim["scalar"])
    if not scalar:
        spatial = num_modes // 2
        strength = np.repeat(np.repeat(strength, 2, axis=0), 2, axis=1)
        blocks = _number(sim["rmc"]["stdQ_polarizedmode"]) * randn(
            (2, 2, spatial)
        )
        polarised = np.zeros((num_modes, num_modes))
        for mode in range(spatial):
            part = slice(2 * mode, 2 * mode + 2)
            polarised[part, part] = blocks[:, :, mode]
        strength[polarised != 0] = polarised[polarised != 0]
    np.fill_diagonal(strength, 0)
    if not scalar:
        strength = strength * _polarization_mask(num_modes)
    strength = (strength + strength.conj().T) / 2
    if np.iscomplexobj(strength) and not np.any(strength.imag):
        return strength.real  # Octave stores such a matrix as real
    return strength


def create_rmc_matrices(fiber, sim, num_modes, save_points, *, randn):
    """Return one random skew-hermitian coupling matrix per propagation step."""

    generators = blkdiag_rand(sim["gpu_yes"], randn=randn)
    modes = int(_number(num_modes))
    profiles, dx = _load_mode_profiles(fiber, sim)
    strength = _coupling_strength(fiber, sim, modes, profiles, dx, randn)
    coupling = (
        1j * generators["hermitian"](num_modes, save_points)
        * strength[:, :, np.newaxis]
    )
    return coupling if np.any(coupling.imag) else coupling.real.copy()


__all__ = ["create_rmc_matrices"]
