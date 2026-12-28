"""Corrections of gnlse-python, applied over the faithful port ``compat.gnlse``.  ps, m, W, rad/ps; A(t) = sum A(V) exp(-i V t).

Build the setup and call ``run`` inside the ``with`` block: the default ``atol`` of the corrected setup is None.
"""

import copy
import types

import numpy as np

from . import Corrections
from ..compat import gnlse as port
from ..compat.gnlse import envelopes, model, visualization

corrections = c = Corrections("gnlse-python")
c.declare("default-tolerance", "refers the integration error to a fixed 1e-4, close to the signal itself at low power")
c.declare("frequency-plots", "mirrors the spectrum about the carrier in the four frequency plots")
c.declare("cw-noise", "gives the noise of CWEnvelope N times the power asked, N being the number of points")
c.declare("time-origin", "puts zero delay between two samples: the Raman response starts half a step early")
c.declare("repeated-run", "leaves the dispersion operator shifted, so that a second run() uses it with its halves exchanged")

FREQUENCY_PLOTS = [f"plot_frequency_{kind}{scale}" for kind in ("vs_distance", "for_distance_slice") for scale in ("", "_logarithmic")]


@c.replace("default-tolerance", (model.GNLSESetup, "__init__"))
def _(original):
    def init(self):
        original(self)
        self.rtol, self.atol = 1e-5, None  # None: rtol times the rms value of the state

    return init


@c.replace("default-tolerance", (model.GNLSE, "run"))
def _(original):
    def run(self):
        atol = self.atol
        if atol is None:  # what 'NormControl', 'on' does in the MATLAB code
            self.atol = self.rtol * max(np.sqrt(np.mean(abs(np.fft.ifft(self.A) * self.scale) ** 2)), 1e-12)
        try:
            return original(self)
        finally:
            self.atol = atol

    return run


@c.replace("repeated-run", (model.GNLSE, "run"))
def _(original):
    def run(self):
        D = self.D
        try:
            return original(self)
        finally:
            self.D = D

    return run


@c.replace("time-origin", (model.GNLSE, "__init__"))
def _(original):
    def init(self, setup):
        if None in (getattr(setup, "resolution", None), getattr(setup, "time_window", None)):
            return original(self, setup)  # its own error message
        n, step = setup.resolution, setup.time_window / setup.resolution
        t = np.arange(-n / 2, n / 2) * step
        on_grid = lambda f: lambda _: f(t)
        s = copy.copy(setup)
        s.time_window -= step  # linspace then has the step window / N, and V its right spacing
        if s.raman_model:
            s.raman_model = on_grid(s.raman_model)
        if hasattr(s.pulse_model, "A"):
            s.pulse_model = types.SimpleNamespace(A=on_grid(s.pulse_model.A))
        original(self, s)
        self.t = t

    return init


@c.replace("cw-noise", (envelopes.CWEnvelope, "A"))
def _(original):
    def A(self, T):
        one = copy.copy(self)
        one.Pn = self.Pn / np.size(T)  # Parseval: N lines of power Pn / N
        return original(one, T)

    return A


def _unmirrored(original):
    def plot(solver, *a, **k):
        view = copy.copy(solver)
        view.AW = np.fliplr(solver.AW)  # undoes the fliplr of the original, whose axis is ascending
        return original(view, *a, **k)

    return plot


for _name in FREQUENCY_PLOTS:
    c.replace("frequency-plots", (visualization, _name), (port, _name))(_unmirrored)
