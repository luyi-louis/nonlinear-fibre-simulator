"""Corrections of pyofss 0.9, applied over the faithful port ``compat.pyofss``.  ps, km, W, rad/ps; A(t) = sum A(w) exp(-i w t).

The maintained copy (github.com/galilley/pyofss, tag v2.3) already has "raman-weight", "raman-time" and part of "shock-split-step".
A ``Fibre`` picks its nonlinear functions when it is built: build it inside the ``with`` block.
"""

import numpy as np

from . import Corrections
from ..compat.pyofss import amplifier, linearity, nonlinearity, solver
from ..compat.pyofss.field import fft, ifft

corrections = c = Corrections("pyofss")
c.declare("raman-weight", "convolves with the mean of the Raman response instead of its integral: no time window in factor")
c.declare("raman-time", "sets rs_factor to None after reading it, so that raman_scattering=True stops")
c.declare("shock-with-raman", "leaves the self-steepening term out of the factor i gamma when Raman is on")
c.declare("shock-split-step", "divides by the wings of the pulse, or steepens the power instead of the field")
c.declare("amplifier-power", "ignores the output power asked")
c.declare("linear-cache", "keeps the dispersion of the first domain when a fibre is used on a second one")
c.declare("wdm-loss", "stops when two channels have attenuation")
c.declare("cash-karp", "keeps the fourth-order solution instead of the fifth-order one")
c.declare("dormand-prince", "uses k5 twice in the last stage, so that the error estimate is of third order")
N = nonlinearity.Nonlinearity


@c.replace("raman-weight", (N, "__call__"))
def _(original):
    def call(self, domain):
        original(self, domain)
        self.h_R = self.h_R * domain.window_t

    return call


@c.replace("raman-time", (N, "__init__"))
def _(original):
    def init(self, gamma=None, sim_type=None, self_steepening=False, raman_scattering=False, rs_factor=3e-3, *a, **k):
        original(self, gamma, sim_type, self_steepening, raman_scattering, rs_factor, *a, **k)
        self.rs_factor = rs_factor

    return init


@c.replace("shock-with-raman", (N, "default_f_with_ss_and_rs"))
def _(original):
    def f(self, A, z):
        P = abs(A) ** 2
        raman = self.rs_factor * ifft(1j * self.omega * fft(P))
        return self.factor * ((P + raman) * A + self.ss_factor * ifft(self.omega * fft(P * A)))

    return f


def _steepened(self, power, A, h, B, raman=0.0):
    """exp(h f(A) / A) B, without the division where the field is negligible."""
    inverse = np.divide(1, B, out=np.zeros_like(B), where=abs(B) > 1e-15)
    return np.exp(h * self.factor * (power + raman + self.ss_factor * inverse * ifft(self.omega * fft(power * A)))) * B


@c.replace("shock-split-step", (N, "default_exp_f_with_ss"))
def _(original):
    return lambda self, A, h, B: _steepened(self, abs(A) ** 2, A, h, B)


@c.replace("shock-split-step", (N, "default_exp_f_with_ss_and_rs"))
def _(original):
    return lambda self, A, h, B: _steepened(self, abs(A) ** 2, A, h, B, self.rs_factor * ifft(1j * self.omega * fft(abs(A) ** 2)))


@c.replace("shock-split-step", (N, "default_exp_f_all"))
def _(original):
    def f(self, A, h, B):
        P = abs(A) ** 2
        return _steepened(self, (1 - self.f_R) * P + self.f_R * ifft(self.h_R * fft(P)), A, h, B)

    return f


@c.replace("amplifier-power", (amplifier.Amplifier, "__call__"))
def _(original):
    def call(self, domain, field):
        out = original(self, domain, field)
        return out if self.power is None else out * np.sqrt(self.power * out.shape[-1] / np.sum(abs(out) ** 2))

    return call


@c.replace("linear-cache", (linearity.Linearity, "__call__"))
def _(original):
    def call(self, domain):
        self.cached_factor = None
        return original(self, domain)

    return call


@c.replace("wdm-loss", (linearity.Linearity, "wdm_linearity"))
def _(original):
    def factors(self, domain):
        alpha, self.alpha = self.alpha, None
        try:
            original(self, domain)
        finally:
            self.alpha = alpha
        self.factor = [f - 0.5 * a for f, a in zip(self.factor, (0.0, 0.0) if alpha is None else alpha)]
        return self.factor

    return factors


@c.replace("cash-karp", (solver.Solver, "ck"))
def _(original):
    return staticmethod(lambda A, z, h, f: original(A, z, h, f)[::-1])


@c.replace("dormand-prince", (solver.Solver, "dp"))
def _(original):
    def dp(A, z, h, f):
        seen = []
        fine, coarse = original(A, z, h, lambda a, x: seen.append(f(a, x)) or seen[-1])
        return fine, coarse + h / 40 * (f(fine, z + h) - seen[-1])  # the last stage is taken at the fine solution

    return staticmethod(dp)
