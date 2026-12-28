"""Faithful GPL-3.0-or-later port of the pyLaserPulse pump class."""

from __future__ import annotations

import numpy as np
import scipy.constants as const

from . import utils


class pump:
    """Class for pump light."""

    def __init__(
        self,
        bandwidth,
        lambda_c,
        energy,
        points=2**5,
        lambda_lims=None,
        ASE_scaling=None,
        direction="co",
    ):
        self.points = points
        self.midpoint = int(self.points / 2)
        self.lambda_c = lambda_c
        self.bandwidth = bandwidth
        self.energy = energy
        axis = np.linspace(
            -1 * self.midpoint, (self.points - 1) / 2, self.points
        )
        self.lambda_lims = lambda_lims
        self.ASE_scaling = ASE_scaling

        if lambda_lims is None:
            lambda_range = None
            if self.bandwidth <= 10e-9:
                lambda_range = 10e-9
            else:
                lambda_range = self.bandwidth + 2e-9
            lambda_max = lambda_c + lambda_range / 2
            omega_range = 4 * np.pi * (
                const.c / lambda_c - const.c / lambda_max
            )
            self.omega_c = 2 * np.pi * const.c / self.lambda_c
        elif lambda_lims[0] < lambda_c < lambda_lims[1]:
            omega_lims = [
                2 * np.pi * const.c / lim for lim in lambda_lims[::-1]
            ]
            omega_range = np.abs(np.diff(omega_lims))
            self.omega_c = np.average(omega_lims)
        else:
            raise ValueError(
                "The pump wavelength lies outside the grid wavelength"
                " range:\nlambda_c = %f nm,\nlambda_lims[0] = %f nm"
                "\nlambda_lims[1] = %f nm."
                % (
                    1e9 * lambda_c,
                    1e9 * lambda_lims[0],
                    1e9 * lambda_lims[1],
                )
            )

        self.ASE_scaling = ASE_scaling

        self.dOmega = omega_range / self.points
        self.omega_window = self.dOmega * axis + self.omega_c
        self.energy_window = const.hbar * self.omega_window
        self.lambda_window = 2 * np.pi * const.c / self.omega_window
        self.d_wl = np.gradient(-1 * self.lambda_window)

        if self.bandwidth < 2 * np.max(self.d_wl):
            self.bandwidth = 2 * np.max(self.d_wl)

        self.spectrum = np.zeros((self.points))
        self.spectrum[
            np.abs(self.lambda_window - self.lambda_c) ** 2
            < np.abs(self.bandwidth / 2) ** 2
        ] = 1
        self.spectrum /= np.sum(self.spectrum * self.dOmega)
        self.spectrum *= energy
        self.spectrum = 0.5 * self.spectrum[None, :].repeat(2, axis=0)

        self.direction = np.ones_like(self.spectrum)
        if direction == "counter":
            self.propagated_spectrum = np.zeros_like(self.spectrum)
            self.direction *= -1

        self.high_res_samples = []
        self.high_res_sample_points = []

    def get_ESD_and_PSD(self, spectrum, repetition_rate):
        """Calculate the native pump energy and power spectral densities."""

        energy_spectral_density, power_spectral_density = (
            utils.get_ESD_and_PSD(
                self.lambda_window, spectrum, repetition_rate
            )
        )
        return energy_spectral_density, power_spectral_density


__all__ = ["pump"]
