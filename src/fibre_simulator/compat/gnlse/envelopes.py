"""Envelope profiles from the pinned ``gnlse-python`` snapshot.

This compatibility module deliberately keeps the original arithmetic order,
attribute names, lack of validation, global RNG and base-class calling
convention.
"""

from __future__ import annotations

import numpy as np


class Envelope:
    """Native abstract placeholder, including its one-argument method quirk."""

    def A(T):  # noqa: N805 - source compatibility: there is deliberately no self
        raise NotImplementedError()


class SechEnvelope(Envelope):
    """Native hyperbolic-secant field envelope."""

    def __init__(self, Pmax, FWHM):
        self.name = "Hyperbolic secant envelope"
        self.Pmax = Pmax
        self.FWHM = FWHM

    def A(self, T):
        m = 2 * np.log(1 + np.sqrt(2))
        return np.sqrt(self.Pmax) * 2 / (
            np.exp(m * T / self.FWHM) + np.exp(-m * T / self.FWHM)
        )


class GaussianEnvelope(Envelope):
    """Native Gaussian field envelope."""

    def __init__(self, Pmax, FWHM):
        self.name = "Gaussian envelope"
        self.Pmax = Pmax
        self.FWHM = FWHM

    def A(self, T):
        m = 4 * np.log(2)
        return np.sqrt(self.Pmax) * np.exp(
            -m * 0.5 * T**2 / self.FWHM**2
        )


class LorentzianEnvelope(Envelope):
    """Native Lorentzian field envelope."""

    def __init__(self, Pmax, FWHM):
        self.name = "Lorentzian envelope"
        self.Pmax = Pmax
        self.FWHM = FWHM

    def A(self, T):
        m = 2 * np.sqrt(np.sqrt(2) - 1)
        return np.sqrt(self.Pmax) / (1 + (m * T / self.FWHM) ** 2)


class CWEnvelope(Envelope):
    """Native continuous-wave field, including its global random state."""

    def __init__(self, Pmax, Pn=0):
        self.name = "Continious Wave"
        self.Pmax = Pmax
        self.Pn = Pn

    def A(self, T):
        cw = np.fft.ifft(np.sqrt(self.Pmax) * np.ones(np.size(T)))
        noise = 0
        if self.Pn:
            noise = np.sqrt(self.Pn) * np.exp(
                1j * 2 * np.pi * np.random.rand(np.size(T))
            )
        return np.fft.fft(cw + noise)
