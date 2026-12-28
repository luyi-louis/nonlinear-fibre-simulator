"""Faithful continuous-wave generator from GPL-3.0-or-later ``pyofss``."""

from __future__ import annotations

from numpy import pi
from scipy import exp, sqrt


class Cw:
    def __init__(
        self,
        name="cw",
        peak_power=0.0,
        offset_nu=0.0,
        initial_phase=0.0,
        channel=0,
    ):
        self.name = name
        self.peak_power = peak_power
        self.offset_nu = offset_nu
        self.initial_phase = initial_phase
        self.channel = channel

        self.field = None

    def __call__(self, domain, field):
        self.field = field

        phase = self.initial_phase
        phase += 2.0 * pi * self.offset_nu * domain.t
        shape = sqrt(self.peak_power) * exp(-(1j * phase))

        if domain.channels > 1:
            self.field[self.channel] += shape
        else:
            self.field += shape

        return self.field


__all__ = ["Cw"]
