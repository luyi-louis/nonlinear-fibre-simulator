"""Faithful ideal amplifier from GPL-3.0-or-later ``pyofss``."""

from __future__ import annotations

from scipy import power, sqrt

from .field import fft, ifft


class Amplifier:
    def __init__(self, name="amplifier", gain=None, power=None):
        self.name = name

        if (gain is None) and (power is None):
            print("Amplifier has not been given gain or power parameter")
        if (gain is not None) and (power is not None):
            print("Amplifier given both gain and power parameters")

        self.gain = gain
        self.power = power

        self.field = None

    def __call__(self, domain, field):
        self.field = fft(field)

        if self.gain is not None:
            G = power(10, 0.1 * self.gain)
            sqrt_G = sqrt(G)

            if domain.channels > 1:
                self.field[0] *= sqrt_G
                self.field[1] *= sqrt_G
            else:
                self.field *= sqrt_G

        if self.power is not None:
            pass

        return ifft(self.field)


__all__ = ["Amplifier"]
