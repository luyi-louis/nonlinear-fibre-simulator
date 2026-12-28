"""Dispersion behaviour from the pinned ``gnlse-python`` snapshot.

Arithmetic order, mutation and the historical ``np.math.factorial`` access are
intentional compatibility constraints for both admitted native models.
"""

from __future__ import annotations

import numpy as np
from scipy import interpolate

from .constants import c


class Dispersion:
    """Native loss holder used by the admitted Taylor model."""

    def __init__(self, loss):
        self.loss = loss

    def D(V):
        """Keep the native placeholder and its missing instance parameter."""

        raise NotImplementedError('Dispersion not implemented')

    def calc_loss(self):
        """Create ``alpha`` using the source expression and return ``None``."""

        self.alpha = np.log(10 ** (self.loss / 10))


class DispersionFiberFromTaylor(Dispersion):
    """Native Taylor series for the linear frequency-domain operator."""

    def __init__(self, loss, betas):
        self.loss = loss
        self.betas = betas

    def D(self, V):
        self.calc_loss()
        B = sum(
            beta / np.math.factorial(index + 2) * V ** (index + 2)
            for index, beta in enumerate(self.betas)
        )
        L = 1j * B - self.alpha / 2
        return L


class DispersionFiberFromInterpolation(Dispersion):
    """Native cubic interpolation of propagation constants."""

    def __init__(self, loss, neff, lambdas, central_wavelength):
        self.loss = loss
        self.neff = neff
        self.lambdas = lambdas
        self.w0 = (2.0 * np.pi * c) / central_wavelength

    def D(self, V):
        omega = 2 * np.pi * c / self.lambdas
        dOmega = V[1] - V[0]
        Bet = self.neff * omega / c * 1e9

        fun_interpolation = interpolate.interp1d(
            omega,
            Bet,
            kind="cubic",
            fill_value="extrapolate",
        )

        B = fun_interpolation(V + self.w0)
        B0 = fun_interpolation(self.w0)
        B0plus = fun_interpolation(self.w0 + dOmega)
        B0minus = fun_interpolation(self.w0 - dOmega)
        B1 = (B0plus - B0minus) / (2 * dOmega)

        self.calc_loss()

        L = 1j * (B - (B0 + B1 * V)) - self.alpha / 2
        return L


__all__ = [
    "Dispersion",
    "DispersionFiberFromInterpolation",
    "DispersionFiberFromTaylor",
]
