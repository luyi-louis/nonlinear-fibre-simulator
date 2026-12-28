"""Pure dispersion helpers from the pinned ``laserfun`` snapshot.

The expressions intentionally retain the source arithmetic and engineering
units.  They belong to the source-specific compatibility layer, not to a
future normalized simulator API.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate


C_MKS = 299792458.0
C_NMPS = C_MKS * 1e9 / 1e12


def D2_to_beta2(wavelength_nm, D2):
    """Convert ``D`` [ps/nm/km] to beta2 [ps²/km]."""

    return -(wavelength_nm**2) / (2.0 * np.pi * C_NMPS) * D2


def beta2_to_D2(wavelength_nm, beta2):
    """Convert beta2 [ps²/km] to ``D`` [ps/nm/km]."""

    return -(2.0 * np.pi * C_NMPS) / (wavelength_nm**2) * beta2


def D3_to_beta3(wavelength_nm, D2, D3):
    """Convert dispersion and slope to beta3 [ps³/km]."""

    term_slope = (wavelength_nm**4) / (4.0 * np.pi**2 * C_NMPS**2) * D3
    term_D = (wavelength_nm**3) / (2.0 * np.pi**2 * C_NMPS**2) * D2
    return term_slope + term_D


def beta3_to_D3(wavelength_nm, beta3, D2=None, beta2=None):
    """Convert beta3 [ps³/km] to the native dispersion-slope convention."""

    if D2 is None:
        if beta2 is None:
            raise ValueError("Provide either D2 or beta2.")
        D2 = beta2_to_D2(wavelength_nm, beta2)

    return (4.0 * np.pi**2 * C_NMPS**2 / wavelength_nm**4) * beta3 - (
        2.0 / wavelength_nm
    ) * D2


def _central_difference(func, x0, dx=1e-6, n=1):
    """Reproduce the source's central stencils up to third order."""

    if n == 1:
        return (func(x0 + dx) - func(x0 - dx)) / (2 * dx)
    elif n == 2:
        return (func(x0 + dx) - 2 * func(x0) + func(x0 - dx)) / (dx**2)
    elif n == 3:
        return (
            -func(x0 + 2 * dx)
            + 2 * func(x0 + dx)
            - 2 * func(x0 - dx)
            + func(x0 - 2 * dx)
        ) / (2 * dx**3)
    else:
        raise NotImplementedError("Only derivatives up to order 3 are implemented.")


class TreacyCompressor:
    def __init__(
        self,
        lines_per_mm,
        incident_angle_degrees=None,
        littrow_wavelength_nm=None,
    ):
        self.d = 1.0e-3 / lines_per_mm

        if (
            incident_angle_degrees is not None
            and littrow_wavelength_nm is not None
        ):
            raise ValueError(
                "Cannot specify both incident_angle_degrees and "
                "littrow_wavelength_nm."
            )

        if incident_angle_degrees is not None:
            val = incident_angle_degrees * 2.0 * np.pi / 360.0
            self.g = val
        elif littrow_wavelength_nm is not None:
            l = littrow_wavelength_nm * 1e-9
            arg = l / (2 * self.d)
            if arg > 1.0:
                raise ValueError(
                    f"Wavelength {littrow_wavelength_nm} nm is too long for "
                    f"grating {lines_per_mm} l/mm (Littrow angle undefined)."
                )
            self.g = np.arcsin(arg)
        else:
            raise ValueError(
                "Must provide either incident_angle_degrees or "
                "littrow_wavelength_nm."
            )

    def calc_dispersion(
        self,
        wavelength_nm,
        grating_separation_meters,
        order=[2, 3, 4],
    ):
        if isinstance(order, (list, np.ndarray)):
            return np.array(
                [
                    self.calc_dispersion(
                        wavelength_nm, grating_separation_meters, item
                    )
                    for item in order
                ]
            )

        if order < 2:
            raise ValueError("Order must be >= 2.")

        if order == 2:
            res_s2 = 2.0 * self.calc_dt_dw_singlepass(
                wavelength_nm, grating_separation_meters
            )
            return res_s2 * (1.0e12) ** 2

        def gdd_from_w(w):
            l_meters = 2 * np.pi * C_MKS / w
            return self.calc_dispersion(
                l_meters * 1e9, grating_separation_meters, order=2
            )

        w0 = 2 * np.pi * C_MKS / (wavelength_nm * 1e-9)
        n_deriv = order - 2
        res = _central_difference(
            gdd_from_w, w0, dx=w0 * 1e-5, n=n_deriv
        )
        return res * (1.0e12) ** n_deriv

    def calc_dispersion_D(self, wavelength_nm, grating_separation_meters):
        disp = self.calc_dispersion(
            wavelength_nm, grating_separation_meters, order=[2, 3]
        )

        if disp.ndim == 2:
            beta2, beta3 = disp
        else:
            beta2, beta3 = disp

        D = beta2_to_D2(wavelength_nm, beta2)
        S = beta3_to_D3(wavelength_nm, beta3, beta2=beta2)
        return D, S

    def calc_theta(self, wavelength_nm):
        arg = wavelength_nm * 1.0e-9 / self.d - np.sin(self.g)

        if np.any(arg < -1) or np.any(arg > 1):
            arg = np.clip(arg, -1.0, 1.0)

        alpha = np.arcsin(arg)
        theta = self.g - alpha
        return theta

    def calc_dt_dw_singlepass(
        self, wavelength_nm, grating_separation_meters
    ):
        G = grating_separation_meters
        l = wavelength_nm * 1.0e-9
        w = 2.0 * np.pi * C_MKS / l
        theta = self.calc_theta(wavelength_nm)
        gamma = self.g
        b = G / np.cos(gamma - theta)

        num = -4.0 * np.pi**2 * C_MKS * b
        denom = (
            w**3
            * self.d**2
            * (
                1.0
                - (
                    2.0 * np.pi * C_MKS / (w * self.d)
                    - np.sin(gamma)
                )
                ** 2
            )
        )
        return num / denom

    def calc_dphi_domega(self, omega, grating_separation_meters):
        wavelength_nm = 1.0e9 * 2.0 * np.pi * C_MKS / omega
        G = grating_separation_meters
        theta = self.calc_theta(wavelength_nm)
        gamma = self.g
        b = G / np.cos(gamma - theta)
        p = b * (1.0 + np.cos(theta))
        return p / C_MKS

    def apply_phase_to_pulse(self, grating_separation_meters, pulse):
        w0 = pulse.centerfrequency_THz * 2.0 * np.pi * 1.0e12
        w_grid = pulse.w_THz * 1.0e12
        l_meters = 2.0 * np.pi * C_MKS / w_grid

        arg = l_meters / self.d - np.sin(self.g)
        diffraction_mask = (arg < 1.0 - 1e-12) & (w_grid > 0)

        y_gdd = np.zeros_like(w_grid)
        y_gdd[diffraction_mask] = 2.0 * self.calc_dt_dw_singlepass(
            1e9 * l_meters[diffraction_mask],
            grating_separation_meters,
        )

        w0_idx = np.argmin(np.abs(w_grid - w0))
        gd_rel = np.zeros_like(w_grid)

        if w0_idx < len(w_grid) - 1:
            gd_rel[w0_idx:] = integrate.cumulative_trapezoid(
                y_gdd[w0_idx:], w_grid[w0_idx:], initial=0
            )
        if w0_idx > 0:
            gd_rel[: w0_idx + 1] = integrate.cumulative_trapezoid(
                y_gdd[: w0_idx + 1][::-1],
                w_grid[: w0_idx + 1][::-1],
                initial=0,
            )[::-1]

        phase = np.zeros_like(w_grid)
        if w0_idx < len(w_grid) - 1:
            phase[w0_idx:] = integrate.cumulative_trapezoid(
                gd_rel[w0_idx:], w_grid[w0_idx:], initial=0
            )
        if w0_idx > 0:
            phase[: w0_idx + 1] = integrate.cumulative_trapezoid(
                gd_rel[: w0_idx + 1][::-1],
                w_grid[: w0_idx + 1][::-1],
                initial=0,
            )[::-1]

        phase -= phase[w0_idx]

        pulse.aw = pulse.aw * np.exp(1j * phase)
        pulse.aw[~diffraction_mask] = 0.0


__all__ = [
    "D2_to_beta2",
    "D3_to_beta3",
    "TreacyCompressor",
    "beta2_to_D2",
    "beta3_to_D3",
]
