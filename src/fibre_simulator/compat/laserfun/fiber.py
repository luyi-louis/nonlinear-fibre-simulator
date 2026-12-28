"""Fibre behaviour of the pinned ``laserfun`` snapshot."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import InterpolatedUnivariateSpline as IUSpline
from scipy.special import factorial

from .pulse import C_NM_PER_PS, Pulse


class Fiber:
    """Compatibility fibre for the admitted static and callback-driven lots."""

    def __init__(
        self,
        length: float = 0.1,
        center_wl_nm: float = 1550,
        dispersion_format: str = "GVD",
        dispersion: Sequence[float] = (0,),
        gamma_W_m: float = 0.0,
        loss_dB_per_m: float = 0,
    ) -> None:
        self.length = length
        self.fiberspecs: dict[str, str] = {}
        self.center_wavelength = center_wl_nm
        self.gamma = gamma_W_m
        self.alpha = loss_dB_per_m
        self.fiberspecs["dispersion_format"] = dispersion_format

        if dispersion_format == "GVD":
            self.betas = np.copy(np.array(dispersion))
        elif dispersion_format in ("D", "n"):
            if np.any(np.isnan(dispersion)):
                raise ValueError("Dispersion cannot contain NaN values.")
            self.x = dispersion[0]
            self.y = dispersion[1]
        else:
            raise ValueError("Dispersion format not recognized.")

        self.dispersion_changes_with_z = False
        self.alpha_changes_with_z = False
        self.gamma_changes_with_z = False

    def set_dispersion_function(
        self, dispersion_function, dispersion_format: str = "GVD"
    ) -> None:
        self.dispersion_changes_with_z = True
        self.fiberspecs["dispersion_format"] = dispersion_format
        self.dispersion_function = dispersion_function

    def set_gamma_function(self, gamma_function) -> None:
        self.gamma_function = gamma_function
        self.gamma_changes_with_z = True

    def set_alpha_function(self, gamma_function) -> None:
        # Preserve the native misnamed argument and storage behaviour.
        self.alpha_function = gamma_function
        self.alpha_changes_with_z = True

    def get_gamma(self, z: float = 0) -> float:
        if self.gamma_changes_with_z:
            gamma = self.gamma_function(z)
        else:
            gamma = self.gamma
        if not np.isfinite(gamma):
            raise ValueError(f"Invalid gamma: {gamma}")
        return gamma

    def get_alpha(self, z: float = 0) -> float:
        if self.alpha_changes_with_z:
            alpha = self.alpha_function(z)
        else:
            alpha = self.alpha
        if not np.isfinite(alpha):
            raise ValueError(f"Invalid alpha: {alpha}")
        return alpha

    def get_B(self, pulse: Pulse, z: float = 0) -> np.ndarray:
        dispersion_format = self.fiberspecs["dispersion_format"]

        if self.dispersion_changes_with_z:
            if dispersion_format == "D" or dispersion_format == "n":
                self.x, self.y = self.dispersion_function(z)
            if dispersion_format == "GVD":
                self.betas = np.array(self.dispersion_function(z))

        propagation_constant = np.zeros((pulse.npts,))

        if dispersion_format == "D":
            if not np.all(np.isfinite(self.x)):
                raise ValueError(f"Invalid wavelength array: {self.x}")
            if not np.all(np.isfinite(self.y)):
                raise ValueError(f"Invalid D array: {self.y}")

            wavelengths = self.x * 1e-9
            supplied_angular_frequency = (
                2 * np.pi * 1e-12 * 3e8 / wavelengths
            )
            refractive_index = cumulative_trapezoid(
                cumulative_trapezoid(
                    -3e8 * self.y * 1e-12 / 1e-9 / 1e3 / wavelengths,
                    wavelengths,
                    initial=0,
                ),
                wavelengths,
                initial=0,
            )
            supplied_betas = refractive_index * 2 * np.pi / wavelengths
            interpolator = IUSpline(
                supplied_angular_frequency[::-1], supplied_betas[::-1]
            )
            propagation_constant = interpolator(pulse.w_THz)

        elif dispersion_format == "GVD":
            fiber_omega0 = 2 * np.pi * C_NM_PER_PS / self.center_wavelength
            betas = self.betas
            for index in range(len(betas)):
                betas[index] = betas[index]
                propagation_constant = propagation_constant + (
                    betas[index]
                    / factorial(index + 2)
                    * (pulse.w_THz - fiber_omega0) ** (index + 2)
                )

        elif dispersion_format == "n":
            if not np.all(np.isfinite(self.x)):
                raise ValueError(f"Invalid wavelength array: {self.x}")
            if not np.all(np.isfinite(self.y)):
                raise ValueError(f"Invalid n array: {self.y}")

            supplied_angular_frequency = (
                2 * np.pi * 1e-12 * 3e8 / (self.x * 1e-9)
            )
            supplied_betas = self.y * 2 * np.pi / (self.x * 1e-9)
            interpolator = IUSpline(
                supplied_angular_frequency[::-1], supplied_betas[::-1]
            )
            propagation_constant = interpolator(pulse.w_THz)

        if (
            dispersion_format == "GVD"
            or dispersion_format == "D"
            or dispersion_format == "n"
        ):
            center_index = np.argmin(np.abs(pulse.v_THz))
            slope = np.gradient(propagation_constant) / np.gradient(pulse.w_THz)
            propagation_constant = (
                propagation_constant
                - slope[center_index] * pulse.v_THz
                - propagation_constant[center_index]
            )

        if not np.all(np.isfinite(propagation_constant)):
            raise ValueError(
                "Beta array invalid. \
                             Check dispersion parameters."
            )

        return propagation_constant

