"""Stepper orchestration from GPL-3.0-or-later ``pyofss``.

Storage persistence, strict acceptance thresholds and failure behavior are
intentional compatibility constraints.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .solver import Solver
from .storage import Storage


class Stepper:
    def __init__(
        self,
        traces=1,
        local_error=1.0e-6,
        method="RK4",
        f=None,
        length=1.0,
        total_steps=100,
    ):
        self.traces = traces
        self.local_error = local_error

        if method.upper().startswith("A"):
            self.adaptive = True
            self.method = method[1:]
        else:
            self.adaptive = False
            self.method = method

        self.solver = Solver(self.method, f)
        self.step = self.solver

        self.length = length
        self.total_steps = total_steps
        self.storage = Storage()

        self.total_attempts = 100
        self.steps_max = 50000
        self.safety = 0.9
        self.max_factor = 10.0
        self.min_factor = 0.2

        self.eta = self.solver.errors[self.method.lower()]
        self.A_out = None

    def __call__(self, A):
        self.storage.reset_fft_counter()

        if self.adaptive:
            return self.adaptive_stepper(A)
        else:
            return self.standard_stepper(A)

    def standard_stepper(self, A):
        self.A_out = A
        h = self.length / self.total_steps
        zs = np.linspace(0.0, self.length, self.total_steps + 1)

        if self.traces != self.total_steps:
            trace_zs = np.linspace(0.0, self.length, self.traces + 1)

        if self.traces != 1:
            self.storage.append(zs[0], self.A_out)

        for z in zs[:-1]:
            if self.solver.embedded:
                self.A_out, A_other = self.step(self.A_out, z, h)
            else:
                self.A_out = self.step(self.A_out, z, h)

            if self.traces != 1:
                self.storage.append(z + h, self.A_out)

        self.storage.store_current_fft_count()

        if self.traces > 1 and (self.traces != self.total_steps):
            self.storage.interpolate_As_for_z_values(trace_zs)

        return self.A_out

    @staticmethod
    def relative_local_error(A_fine, A_coarse):
        norm_fine = linalg.norm(A_fine)

        if norm_fine != 0.0:
            return linalg.norm(A_fine - A_coarse) / norm_fine
        else:
            return linalg.norm(A_fine - A_coarse)

    def adaptive_stepper(self, A):
        self.A_out = A
        z = 0.0

        if self.traces > self.total_steps:
            h = self.length / self.traces
        else:
            h = self.length / self.total_steps

        f_eta = np.power(2, self.eta - 1.0)
        f_alpha = f_eta / (f_eta - 1.0)
        f_beta = 1.0 / (f_eta - 1.0)

        if self.traces > 1:
            zs = np.linspace(0.0, self.length, self.traces + 1)

        if self.traces != 1:
            self.storage.append(z, self.A_out)

        for s in range(1, self.steps_max):
            if (z + h) > self.length:
                h = self.length - z

            for ta in range(0, self.total_attempts):
                h_half = 0.5 * h
                z_half = z + h_half

                if self.solver.embedded:
                    A_fine, A_coarse = self.step(self.A_out, z, h)
                else:
                    A_half = self.step(self.A_out, z, h_half)
                    A_fine = self.step(A_half, z_half, h_half)
                    A_coarse = self.step(self.A_out, z, h)

                delta = self.relative_local_error(A_fine, A_coarse)
                h_temp = h

                if delta > 0.0:
                    error_ratio = self.local_error / delta
                    factor = self.safety * np.power(
                        error_ratio, 1.0 / self.eta
                    )
                    h = h_temp * min(
                        self.max_factor, max(self.min_factor, factor)
                    )
                else:
                    h = h_temp * self.max_factor

                if delta < 2.0 * self.local_error:
                    z += h_temp

                    if self.solver.embedded:
                        self.A_out = A_fine
                    else:
                        self.A_out = f_alpha * A_fine - f_beta * A_coarse

                    self.storage.step_sizes.append((z, h_temp))

                    if self.traces != 1:
                        self.storage.append(z, self.A_out)

                    break
            else:
                raise Exception("Failed to set suitable step-size")

            if z >= self.length:
                self.storage.store_current_fft_count()

                if self.traces > 1:
                    self.storage.interpolate_As_for_z_values(zs)

                return self.A_out

        raise Exception("Failed to complete with maximum steps allocated")


__all__ = ["Stepper"]
