"""Stateful nonlinearity from GPL-3.0-or-later ``pyofss``.

Historical dispatch, state order, missing WDM returns and the overwritten Raman
factor are intentional compatibility constraints.
"""

from __future__ import annotations

import numpy as np

from .field import fft, fftshift, ifft
from .nonlinearity_helpers import calculate_raman_term


class Nonlinearity:
    def __init__(
        self,
        gamma=None,
        sim_type=None,
        self_steepening=False,
        raman_scattering=False,
        rs_factor=3e-3,
        use_all=False,
        tau_1=12.2e-3,
        tau_2=32.0e-3,
        f_R=0.18,
    ):
        self.gamma = gamma
        self.self_steepening = self_steepening
        self.raman_scattering = raman_scattering
        self.rs_factor = rs_factor
        self.use_all = use_all

        self.tau_1 = tau_1
        self.tau_2 = tau_2
        self.f_R = f_R

        self.generate_nonlinearity = getattr(
            self, "%s_nonlinearity" % sim_type, self.default_nonlinearity
        )

        if use_all:
            print("Using general expression for nonlinearity")
            self.non = getattr(
                self, "%s_f_all" % sim_type, self.default_f_all
            )
            self.exp_non = getattr(
                self, "%s_exp_f_all" % sim_type, self.default_exp_f_all
            )
        else:
            if self.self_steepening and self.raman_scattering:
                print("Using self_steepening and raman_scattering")
                self.non = getattr(
                    self,
                    "%s_f_with_ss_and_rs" % sim_type,
                    self.default_f_with_ss_and_rs,
                )
                self.exp_non = getattr(
                    self,
                    "%s_exp_f_with_ss_and_rs" % sim_type,
                    self.default_exp_f_with_ss_and_rs,
                )
            elif self.self_steepening:
                print("Using self_steepening")
                self.non = getattr(
                    self, "%s_f_with_ss" % sim_type, self.default_f_with_ss
                )
                self.exp_non = getattr(
                    self,
                    "%s_exp_f_with_ss" % sim_type,
                    self.default_exp_f_with_ss,
                )
            elif self.raman_scattering:
                print("Using raman_scattering")
                self.non = getattr(
                    self, "%s_f_with_rs" % sim_type, self.default_f_with_rs
                )
                self.exp_non = getattr(
                    self,
                    "%s_exp_f_with_rs" % sim_type,
                    self.default_exp_f_with_rs,
                )
            else:
                self.non = getattr(self, "%s_f" % sim_type, self.default_f)
                self.exp_non = getattr(
                    self, "%s_exp_f" % sim_type, self.default_exp_f
                )

        self.ss_factor = None
        self.rs_factor = None
        self.h_R = None
        self.omega = None
        self.centre_omega = None
        self.factor = None

    def __call__(self, domain):
        self.centre_omega = domain.centre_omega
        self.omega = fftshift(domain.omega - domain.centre_omega)

        if self.self_steepening:
            self.ss_factor = 1.0 / self.centre_omega
        else:
            self.ss_factor = 0.0

        if self.use_all:
            self.h_R = fft(
                calculate_raman_term(domain, self.tau_1, self.tau_2)
            )
        else:
            self.h_R = 0.0

        self.generate_nonlinearity()

    def default_nonlinearity(self):
        if self.gamma is None:
            self.factor = 0.0
        else:
            self.factor = 1j * self.gamma

    def wdm_nonlinearity(self):
        if self.gamma is None:
            self.factor = (0.0, 0.0)
        else:
            self.factor = (1j * self.gamma[0], 1j * self.gamma[1])

    def default_f_all(self, A, z):
        term_spm = np.abs(A) ** 2
        convolution = ifft(self.h_R * fft(term_spm))
        p = fft(
            A * (1.0 - self.f_R) * term_spm
            + self.f_R * A * convolution
        )
        return ifft(self.factor * (1.0 + self.omega * self.ss_factor) * p)

    def default_exp_f_all(self, A, h, B):
        term_spm = np.abs(A) ** 2
        convolution = ifft(self.h_R * fft(term_spm))
        p = fft((1.0 - self.f_R) * term_spm + self.f_R * convolution)
        return (
            np.exp(
                h
                * ifft(
                    self.factor
                    * (1.0 + self.omega * self.ss_factor)
                    * p
                )
            )
            * B
        )

    def default_f_with_ss(self, A, z):
        term_spm = np.abs(A) ** 2 * A
        term_ss = self.ss_factor * ifft(self.omega * fft(term_spm))
        return self.factor * (term_spm + term_ss)

    def default_exp_f_with_ss(self, A, h, B):
        term_spm = np.abs(A) ** 2
        term_ss = (self.ss_factor / B) * ifft(
            self.omega * fft(term_spm * A)
        )
        return np.exp(h * self.factor * (term_spm + term_ss)) * B

    def default_f_with_rs(self, A, z):
        term_spm = np.abs(A) ** 2
        term_rs = self.rs_factor * ifft(1j * self.omega * fft(term_spm))
        return self.factor * (term_spm + term_rs) * A

    def default_exp_f_with_rs(self, A, h, B):
        term_spm = np.abs(A) ** 2
        term_rs = self.rs_factor * ifft(1j * self.omega * fft(term_spm))
        return np.exp(h * self.factor * (term_spm + term_rs)) * B

    def default_f_with_ss_and_rs(self, A, z):
        term_spm = np.abs(A) ** 2
        term_ss = self.ss_factor * ifft(self.omega * fft(term_spm * A))
        term_rs = self.rs_factor * ifft(1j * self.omega * fft(term_spm))
        return self.factor * (term_spm + term_rs) * A + term_ss

    def default_exp_f_with_ss_and_rs(self, A, h, B):
        term_spm = np.abs(A) ** 2
        term_ss = (self.ss_factor / B) * ifft(
            self.omega * fft(term_spm * A)
        )
        term_rs = self.rs_factor * ifft(1j * self.omega * fft(term_spm))
        return np.exp(
            h * self.factor * (term_spm + term_ss + term_rs)
        ) * B

    def default_f(self, A, z):
        return self.factor * np.abs(A) ** 2 * A

    def default_exp_f(self, A, h, B):
        return np.exp(h * self.factor * np.abs(A) ** 2) * B

    def wdm_f_with_ss(self, As, z):
        self.wdm_f(As, z)

    def wdm_exp_f_with_ss(self, As, h, Bs):
        self.wdm_exp_f(As, h, Bs)

    def wdm_f_with_rs(self, As, z):
        self.wdm_f(As, z)

    def wdm_exp_f_with_rs(self, As, h, Bs):
        self.wdm_exp_f(As, h, Bs)

    def wdm_f_with_ss_and_rs(self, As, z):
        self.wdm_f(As, z)

    def wdm_exp_f_with_ss_and_rs(self, As, h, Bs):
        self.wdm_exp_f(As, h, Bs)

    def wdm_f(self, As, z):
        return np.asarray(
            [
                self.factor[0]
                * (np.abs(As[0]) ** 2 + 2.0 * np.abs(As[1]) ** 2)
                * As[0],
                self.factor[1]
                * (np.abs(As[1]) ** 2 + 2.0 * np.abs(As[0]) ** 2)
                * As[1],
            ]
        )

    def wdm_exp_f(self, As, h, Bs):
        return np.asarray(
            [
                np.exp(
                    h
                    * self.factor[0]
                    * (np.abs(As[0]) ** 2 + 2.0 * np.abs(As[1]) ** 2)
                )
                * Bs[0],
                np.exp(
                    h
                    * self.factor[1]
                    * (np.abs(As[1]) ** 2 + 2.0 * np.abs(As[0]) ** 2)
                )
                * Bs[1],
            ]
        )


__all__ = ["Nonlinearity"]
