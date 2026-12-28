"""Gaussian-beam formulas faithful to the pinned ``laserbeamsize`` source."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def z_rayleigh(w0: float, lambda0: float, M2: float = 1) -> float:
    return np.pi * w0**2 / lambda0 / M2


def beam_radius(
    w0: float,
    lambda0: float,
    z: float | npt.NDArray[np.floating],
    z0: float = 0,
    M2: float = 1,
) -> float | npt.NDArray[np.floating]:
    zz = (z - z0) / z_rayleigh(w0, lambda0, M2)
    return w0 * np.sqrt(1 + zz**2)


def magnification(
    w0: float, lambda0: float, s: float, f: float, M2: float = 1
) -> float:
    zR2 = z_rayleigh(w0, lambda0, M2) ** 2
    return f / np.sqrt((s + f) ** 2 + zR2)


def curvature(
    w0: float,
    lambda0: float,
    z: float,
    z0: float = 0,
    M2: float = 1,
) -> float:
    if z == z0:
        return np.inf
    zR2 = z_rayleigh(w0, lambda0, M2) ** 2
    return (z - z0) + zR2 / (z - z0)


def divergence(w0: float, lambda0: float, M2: float = 1) -> float:
    return 2 * w0 / z_rayleigh(w0, lambda0, M2)


def gouy_phase(
    w0: float, lambda0: float, z: float, z0: float = 0
) -> float:
    zR = z_rayleigh(w0, lambda0)
    return -np.arctan2(z - z0, zR)


def focused_diameter(
    f: float, lambda0: float, d: float, M2: float = 1
) -> float:
    return 4 * M2 * lambda0 * f / (np.pi * d)


def beam_parameter_product(
    Theta: float,
    d0: float,
    Theta_std: float = 0,
    d0_std: float = 0,
) -> tuple[float, float]:
    BPP = Theta * d0 / 4
    if np.isclose(Theta, 0) or np.isclose(d0, 0):
        BPP_std = 0
    else:
        BPP_std = BPP * np.sqrt(
            (Theta_std / Theta) ** 2 + (d0_std / d0) ** 2
        )
    return BPP, BPP_std


def image_distance(
    w0: float, lambda0: float, s: float, f: float, M2: float = 1
) -> float:
    zR2 = z_rayleigh(w0, lambda0, M2) ** 2
    return f * (s * f + s * s + zR2) / ((f + s) ** 2 + zR2)


def artificial_to_original(
    params: npt.NDArray[np.floating],
    errors: npt.NDArray[np.floating],
    f: float,
    hiatus: float = 0,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    art_d0, art_z0, art_Theta, M2, art_zR = params
    art_d0_std, art_z0_std, art_Theta_std, M2_std, art_zR_std = errors

    x2 = art_z0 - f
    denominator_squared = art_zR**2 + x2**2
    V = f / np.sqrt(denominator_squared)
    dV_dz0 = -V * x2 / denominator_squared
    dV_dzR = -V * art_zR / denominator_squared

    orig_d0 = V * art_d0
    orig_d0_std = np.sqrt(
        (V * art_d0_std) ** 2
        + (art_d0 * dV_dz0 * art_z0_std) ** 2
        + (art_d0 * dV_dzR * art_zR_std) ** 2
    )

    orig_z0 = V**2 * x2 + f - hiatus
    d_orig_z0_dz0 = V**2 + 2 * V * x2 * dV_dz0
    d_orig_z0_dzR = 2 * V * x2 * dV_dzR
    orig_z0_std = np.sqrt(
        (d_orig_z0_dz0 * art_z0_std) ** 2
        + (d_orig_z0_dzR * art_zR_std) ** 2
    )

    orig_zR = V**2 * art_zR
    d_orig_zR_dz0 = 2 * V * art_zR * dV_dz0
    d_orig_zR_dzR = V**2 + 2 * V * art_zR * dV_dzR
    orig_zR_std = np.sqrt(
        (d_orig_zR_dz0 * art_z0_std) ** 2
        + (d_orig_zR_dzR * art_zR_std) ** 2
    )

    orig_Theta = art_Theta / V
    d_orig_Theta_dz0 = -art_Theta * dV_dz0 / V**2
    d_orig_Theta_dzR = -art_Theta * dV_dzR / V**2
    orig_Theta_std = np.sqrt(
        (art_Theta_std / V) ** 2
        + (d_orig_Theta_dz0 * art_z0_std) ** 2
        + (d_orig_Theta_dzR * art_zR_std) ** 2
    )

    o_params = np.array([orig_d0, orig_z0, orig_Theta, M2, orig_zR])
    o_errors = np.array(
        [orig_d0_std, orig_z0_std, orig_Theta_std, M2_std, orig_zR_std]
    )
    return o_params, o_errors


__all__ = (
    "z_rayleigh",
    "beam_radius",
    "magnification",
    "image_distance",
    "curvature",
    "divergence",
    "gouy_phase",
    "focused_diameter",
    "beam_parameter_product",
    "artificial_to_original",
)
