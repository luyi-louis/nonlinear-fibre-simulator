"""Faithful super-Gaussian filter from GPL-3.0-or-later ``pyofss``."""

from __future__ import annotations

import numpy as np
from scipy import exp, log, power

from .field import fft, ifft, ifftshift


class FilterError(Exception):
    pass


class OutOfRangeError(FilterError):
    pass


class NotIntegerError(FilterError):
    pass


class Filter:
    def __init__(
        self,
        name="filter",
        width_nu=0.1,
        offset_nu=0.0,
        m=1,
        channel=0,
        using_fwhm=False,
    ):
        if not (1e-6 < width_nu < 1e3):
            raise OutOfRangeError(
                "width_nu is out of range. Must be in (1e-6, 1e3)"
            )

        if not (-100.0 < offset_nu < 100.0):
            raise OutOfRangeError(
                "offset_nu is out of range. Must be in (-100.0, 100.0)"
            )

        if not (0 < m < 50):
            raise OutOfRangeError("m is out of range. Must be in (0, 50)")

        if not (0 <= channel < 2):
            raise OutOfRangeError(
                "channel is out of range. Must be in [0, 2)"
            )

        if int(m) != m:
            raise NotIntegerError("m must be an integer")

        if int(channel) != channel:
            raise NotIntegerError("channel must be an integer")

        self.name = name
        self.width_nu = width_nu
        self.offset_nu = offset_nu
        self.m = m
        self.channel = channel
        self.fwhm_nu = None

        if using_fwhm:
            self.fwhm_nu = width_nu
            self.width_nu *= 0.5 / power(log(2.0), 1.0 / (2 * m))

        self.shape = None
        self.field = None

    def calculate_fwhm(self):
        if self.fwhm_nu is not None:
            return self.fwhm_nu
        return self.width_nu * 2.0 * power(
            log(2.0), 1.0 / (2 * self.m)
        )

    def __call__(self, domain, field):
        self.field = fft(field)

        delta_nu = domain.nu - domain.centre_nu - self.offset_nu
        factor = power(delta_nu / self.width_nu, (2 * self.m))
        self.shape = exp(-0.5 * ifftshift(factor))

        if domain.channels > 1:
            self.field[self.channel] *= self.shape
        else:
            self.field *= self.shape

        return ifft(self.field)

    def transfer_function(self, nu, centre_nu):
        if len(nu) < 8:
            raise OutOfRangeError(
                "Require spectral array with at least 8 values"
            )

        delta_nu = nu - centre_nu - self.offset_nu
        factor = power(delta_nu / self.width_nu, (2 * self.m))
        self.shape = exp(-0.5 * factor)

        return np.abs(self.shape) ** 2

    def __str__(self):
        output_string = [
            "width_nu = {0:f} THz",
            "fwhm_nu = {1:f} THz",
            "offset_nu = {2:f} THz",
            "m = {3:d}",
            "channel = {4:d}",
        ]

        return "\n".join(output_string).format(
            self.width_nu,
            self.calculate_fwhm(),
            self.offset_nu,
            self.m,
            self.channel,
        )


__all__ = ["Filter", "FilterError", "NotIntegerError", "OutOfRangeError"]
