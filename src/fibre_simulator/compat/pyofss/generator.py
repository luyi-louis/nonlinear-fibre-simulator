"""Faithful pulse-train generator from GPL-3.0-or-later ``pyofss``."""

from __future__ import annotations

from scipy import log, power, sqrt

from .bit import Bit
from .gaussian import Gaussian
from .sech import Sech


def convert_pulse_width(width, to_fwhm=True, shape="gaussian", m=1):
    if shape.lower() == "gaussian":
        if to_fwhm:
            return width * 2.0 * power(log(2.0), 1.0 / (2 * m))
        return width * 0.5 / power(log(2.0), 1.0 / (2 * m))
    if shape.lower() == "sech":
        if to_fwhm:
            return width * 2.0 * log(1.0 + sqrt(2.0))
        return width * 0.5 / log(1.0 + sqrt(2.0))
    print("Pulse shape not recognised: %s" % shape)


class Generator:
    def __init__(self, name="generator", bit_stream=None, channel=0):
        self.name = name
        self.bit_stream = bit_stream
        self.channel = channel

        if self.bit_stream is None:
            self.bit_stream = [Bit()]

        self.field = None
        self.shape = None

    def __call__(self, domain, field):
        self.field = field

        for b, bit in enumerate(self.bit_stream):
            if bit["m"] > 0:
                self.shape = Gaussian(**bit())
            else:
                self.shape = Sech(**bit())

            if domain.channels > 1:
                self.field[self.channel] += self.shape.generate(domain.t)
            else:
                self.field += self.shape.generate(domain.t)

        return self.field


__all__ = ["Generator", "convert_pulse_width"]
