"""Stateful linearity from GPL-3.0-or-later ``pyofss``.

The sticky exponential cache and the attenuated WDM branch, which stops, are intentional
compatibility constraints. Pure conversions are reused from the verified lot.
"""

from __future__ import annotations

import numpy as np
from scipy.special import factorial

from .field import fft, fftshift, ifft
from .linearity_conversions import (
    convert_alpha_to_dB,
    convert_alpha_to_linear,
    convert_dispersion_to_engineering,
    convert_dispersion_to_physical,
)


class Linearity:
    def __init__(
        self,
        alpha=None,
        beta=None,
        sim_type=None,
        use_cache=False,
        centre_omega=None,
    ):
        self.alpha = alpha
        self.beta = beta
        self.centre_omega = centre_omega

        self.generate_linearity = getattr(
            self, "%s_linearity" % sim_type, self.default_linearity
        )
        self.lin = getattr(self, "%s_f" % sim_type, self.default_f)

        if use_cache:
            self.exp_lin = getattr(
                self,
                "%s_exp_f_cached" % sim_type,
                self.default_exp_f_cached,
            )
        else:
            self.exp_lin = getattr(
                self, "%s_exp_f" % sim_type, self.default_exp_f
            )

        self.cached_factor = None
        self.factor = None
        self.Domega = None

    def __call__(self, domain):
        return self.generate_linearity(domain)

    def default_linearity(self, domain):
        if self.beta is None:
            self.factor = 0.0
        else:
            if self.centre_omega is None:
                self.Domega = domain.omega - domain.centre_omega
            else:
                self.Domega = domain.omega - self.centre_omega

            terms = 0.0
            for n, beta in enumerate(self.beta):
                terms += beta * np.power(self.Domega, n) / factorial(n)
            self.factor = 1j * fftshift(terms)

        if self.alpha is None:
            return self.factor
        self.factor -= 0.5 * self.alpha
        return self.factor

    def wdm_linearity(self, domain):
        if self.beta is None:
            self.factor = (0.0, 0.0)
        else:
            if self.centre_omega is None:
                self.Domega = (
                    domain.omega - domain.centre_omega,
                    domain.omega - domain.centre_omega,
                )
            else:
                self.Domega = (
                    domain.omega - self.centre_omega[0],
                    domain.omega - self.centre_omega[1],
                )

            terms = [0.0, 0.0]
            for n, beta in enumerate(self.beta[0]):
                terms[0] += (
                    beta * np.power(self.Domega[0], n) / factorial(n)
                )
            for n, beta in enumerate(self.beta[1]):
                terms[1] += (
                    beta * np.power(self.Domega[1], n) / factorial(n)
                )
            self.factor = (
                1j * fftshift(terms[0]),
                1j * fftshift(terms[1]),
            )

        if self.alpha is None:
            return self.factor
        self.factor[0] -= 0.5 * self.alpha[0]
        self.factor[1] -= 0.5 * self.alpha[1]
        return factor

    def default_f(self, A, z):
        return ifft(self.factor * fft(A))

    def default_exp_f(self, A, h):
        return ifft(np.exp(h * self.factor) * fft(A))

    def default_exp_f_cached(self, A, h):
        if self.cached_factor is None:
            print("Caching linear factor")
            self.cached_factor = np.exp(h * self.factor)

        return ifft(self.cached_factor * fft(A))

    def wdm_f(self, As, z):
        return np.asarray(
            [
                ifft(self.factor[0] * fft(As[0])),
                ifft(self.factor[1] * fft(As[1])),
            ]
        )

    def wdm_exp_f(self, As, h):
        return np.asarray(
            [
                ifft(np.exp(h * self.factor[0]) * fft(As[0])),
                ifft(np.exp(h * self.factor[1]) * fft(As[1])),
            ]
        )

    def wdm_exp_f_cached(self, As, h):
        if self.cached_factor is None:
            print("Caching linear factor")
            self.cached_factor = [
                np.exp(h * self.factor[0]),
                np.exp(h * self.factor[1]),
            ]

        return np.asarray(
            [
                ifft(self.cached_factor[0] * fft(As[0])),
                ifft(self.cached_factor[1] * fft(As[1])),
            ]
        )


__all__ = [
    "Linearity",
    "convert_alpha_to_dB",
    "convert_alpha_to_linear",
    "convert_dispersion_to_engineering",
    "convert_dispersion_to_physical",
]
