"""Effective-area nonlinearity from the pinned ``gnlse-python`` snapshot."""

from __future__ import annotations

import numpy as np
from scipy import interpolate

from .constants import c


class Nonlinearity:
    """Native abstract placeholder, including its missing ``self`` argument."""

    def gamma(V):  # noqa: N805 - compatibility with the native signature
        raise NotImplementedError("Nonlinearity not implemented")


class NonlinearityFromEffectiveArea(Nonlinearity):
    """Native frequency-dependent coefficient based on effective mode area."""

    def __init__(
        self,
        neff,
        Aeff,
        lambdas,
        central_wavelength,
        n2=2.7e-20,
        neff_max=None,
    ):
        self.neff = neff
        self.Aeff = Aeff
        self.lambdas = lambdas
        self.w0 = (2.0 * np.pi * c) / central_wavelength
        self.n2 = n2
        self.neff_max = neff_max

    def gamma(self, V):
        omega = 2 * np.pi * c / self.lambdas
        Omega = V + self.w0

        Aeff_interp = interpolate.interp1d(
            omega,
            self.Aeff,
            kind="cubic",
            fill_value="extrapolate",
        )
        neff_interp = interpolate.interp1d(
            omega,
            self.neff,
            kind="cubic",
            fill_value="extrapolate",
        )

        neff = neff_interp(Omega)
        if self.neff_max is not None:
            neff[Omega < omega[-1]] = self.neff_max
        n0 = neff_interp(self.w0)
        Aeff = Aeff_interp(Omega)
        if self.neff_max is not None:
            Aeff[Omega < omega[-1]] = max(self.Aeff)
        Aeff0 = Aeff_interp(self.w0)

        gamma = (
            self.n2
            * self.w0
            * n0
            / c
            / 1e-9
            / neff
            / np.sqrt(Aeff * Aeff0)
        )
        return gamma, np.power(Aeff0 / Aeff, 1.0 / 4)


__all__ = ["Nonlinearity", "NonlinearityFromEffectiveArea"]
