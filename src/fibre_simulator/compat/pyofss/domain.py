"""Faithful domain and unit conversions from the pinned ``pyofss`` source.

This source-specific compatibility module retains validation order, arithmetic,
types and grid conventions from ``pyofss/domain.py`` (GPL-3.0-or-later).  It is
not the future normalized simulator API.
"""

from __future__ import annotations

import numpy as np
from numpy import pi
from scipy.constants import constants


class DomainError(Exception):
    pass


class OutOfRangeError(DomainError):
    pass


class NotIntegerError(DomainError):
    pass


def nu_to_omega(nu):
    return 2.0 * pi * nu


def nu_to_lambda(nu):
    return Domain.vacuum_light_speed / nu


def omega_to_nu(omega):
    return omega / (2.0 * pi)


def omega_to_lambda(omega):
    return 2.0 * pi * Domain.vacuum_light_speed / omega


def lambda_to_nu(Lambda):
    return Domain.vacuum_light_speed / Lambda


def lambda_to_omega(Lambda):
    return 2.0 * pi * Domain.vacuum_light_speed / Lambda


def dnu_to_dlambda(dnu, nu=193.1):
    return Domain.vacuum_light_speed * dnu / (nu**2)


def dlambda_to_dnu(dlambda, Lambda=1550.0):
    return Domain.vacuum_light_speed * dlambda / (Lambda**2)


class Domain:
    vacuum_light_speed = 1.0e-3 * constants.c

    def __init__(
        self,
        total_bits=1,
        samples_per_bit=512,
        bit_width=100.0,
        centre_nu=193.1,
        channels=1,
    ):
        if not (0 < total_bits < 4096):
            raise OutOfRangeError(
                "total_bits is out of range. Must be in (0, 4096)"
            )

        if not (0 < samples_per_bit < 262144):
            raise OutOfRangeError(
                "samples_per_bit is out of range. Must be in (0, 262144)"
            )

        if not (0.01 < bit_width < 10000.0):
            raise OutOfRangeError(
                "bit_width is out of range. Must be in (0.01, 10000.0)"
            )

        if not (185.0 < centre_nu < 400.0):
            raise OutOfRangeError(
                "centre_nu is out of range. Must be in (185.0, 400.0)"
            )

        if not (0 < channels < 3):
            raise OutOfRangeError("channels is out of range. Must be in (0, 3)")

        if int(total_bits) != total_bits:
            raise NotIntegerError("total_bits must be an integer")

        if int(samples_per_bit) != samples_per_bit:
            raise NotIntegerError("samples_per_bit must be an integer")

        if int(channels) != channels:
            raise NotIntegerError("channels must be an integer")

        self.total_bits = total_bits
        self.samples_per_bit = samples_per_bit
        self.bit_width = bit_width
        self.centre_nu = centre_nu

        self.total_samples = self.total_bits * self.samples_per_bit
        self.window_t = self.total_bits * self.bit_width

        self.centre_omega = 2.0 * pi * self.centre_nu
        self.centre_lambda = Domain.vacuum_light_speed / self.centre_nu

        self.t, self.dt = np.linspace(
            0.0, self.window_t, self.total_samples, False, True
        )

        self.window_nu = 1.0 / self.dt
        nu_min = self.centre_nu - 0.5 * self.window_nu
        self.nu, self.dnu = np.linspace(
            nu_min,
            nu_min + self.window_nu,
            self.total_samples,
            False,
            True,
        )

        self.omega = 2.0 * pi * self.nu
        self.domega = 2.0 * pi * self.dnu
        self.window_omega = 2.0 * pi * self.window_nu

        self.Lambda = Domain.vacuum_light_speed / self.nu
        self.dlambda = (
            Domain.vacuum_light_speed * self.dnu / (self.centre_nu**2)
        )
        self.window_lambda = (
            Domain.vacuum_light_speed * self.window_nu / (self.centre_nu**2)
        )

        self.channels = channels

    def __str__(self):
        output_string = [
            "Domain:",
            "total_bits = {0:d}",
            "samples_per_bit = {1:d}",
            "bit_width = {2:.4f} ps",
            "centre_nu = {3:.4f} THz",
            "total_samples = {4:d}",
            "window_t = {5:.4f} ps",
            "centre_omega = {6:.4f} rad / ps",
            "centre_lambda = {7:.4f} nm",
            "dt = {8:.4f} ps",
            "window_nu = {9:.4f} THz",
            "dnu = {10:.4f} THz",
            "window_omega = {11:.4f} rad / ps",
            "domega = {12:.4f} rad / ps",
            "window_lambda = {13:.4f} nm",
            "dlambda = {14:.4f} nm",
            "channels = {15:d}",
        ]

        return "\n\t".join(output_string).format(
            self.total_bits,
            self.samples_per_bit,
            self.bit_width,
            self.centre_nu,
            self.total_samples,
            self.window_t,
            self.centre_omega,
            self.centre_lambda,
            self.dt,
            self.window_nu,
            self.dnu,
            self.window_omega,
            self.domega,
            self.window_lambda,
            self.dlambda,
            self.channels,
        )


__all__ = [
    "Domain",
    "DomainError",
    "NotIntegerError",
    "OutOfRangeError",
    "dlambda_to_dnu",
    "dnu_to_dlambda",
    "lambda_to_nu",
    "lambda_to_omega",
    "nu_to_lambda",
    "nu_to_omega",
    "omega_to_lambda",
    "omega_to_nu",
]
