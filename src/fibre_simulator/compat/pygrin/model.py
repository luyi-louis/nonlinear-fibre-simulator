"""Numerical core of the pinned MIT ``pygrin`` snapshot."""

from __future__ import annotations

import numpy as np


def gradient(pitch, length):
    return 2 * np.pi * pitch / length


def period(grad, length):
    return length * grad / (2 * np.pi)


def parabolic_profile_index(n_0, pitch, length, r):
    return n_0 * (1 - 2 * (np.pi * pitch * r / length) ** 2)


def hyperbolic_secant_profile_index(n_0, alpha, r):
    return np.sqrt(1 + (n_0**2 - 1.0) / np.cosh(alpha * r) ** 2)


def EFL(n_0, pitch, length):
    return length / np.sin(2 * np.pi * pitch) / (2 * np.pi * pitch * n_0)


def FFL(n_0, pitch, length):
    return -length / np.tan(2 * np.pi * pitch) / (2 * np.pi * pitch * n_0)


def BFL(n_0, pitch, length):
    return length + length / np.tan(2 * np.pi * pitch) / (
        2 * np.pi * pitch * n_0
    )


def max_angle(n_0, pitch, length, diameter):
    return n_0 * np.sqrt(
        1 - np.cosh(diameter * pitch * np.pi / length) ** -2
    )


def NA(n_0, pitch, length, diameter):
    return np.sin(max_angle(n_0, pitch, length, diameter))


def ABCD(n_0, pitch, length, z):
    g = gradient(pitch, length)
    cos = np.cos(g * z)
    sin = np.sin(g * z)
    return np.array([[cos, sin / g / n_0], [-n_0 * g * sin, cos]])


def image_distance(n_0, pitch, length, s):
    g = gradient(pitch, length)
    numer = s * np.cos(2 * np.pi * pitch) - np.sin(
        2 * np.pi * pitch
    ) / g / n_0
    denom = (
        n_0 * g * s * np.sin(2 * np.pi * pitch)
        + np.cos(2 * np.pi * pitch)
    )
    return numer / denom


def image_mag(n_0, pitch, length, s):
    g = gradient(pitch, length)
    twopp = 2 * np.pi * pitch
    return 1 / (g * n_0 * s * np.sin(twopp) - np.cos(twopp))


def cardinal_points(n_0, pitch, length, offset=0):
    efl = EFL(n_0, pitch, length)
    ffl = FFL(n_0, pitch, length)
    bfl = BFL(n_0, pitch, length)

    FF = offset + ffl
    FL = offset
    FPP = offset + ffl + efl
    SPP = offset + bfl - efl
    SL = offset + length
    BF = offset + bfl

    return FF, FL, FPP, SPP, SL, BF


def meridional_curve(n_0, pitch, length, r_i, theta_i, npoints=40):
    z = np.linspace(0, length, npoints)
    V = np.array([r_i, n_0 * np.cos(np.pi / 2 - theta_i)])

    r = np.zeros(npoints)
    for i in range(npoints):
        abcd = ABCD(n_0, pitch, length, z[i])
        r[i], _ = np.dot(abcd, V)
    return z, r


def full_meridional_curve(
    n_0, pitch, length, z_obj, r_obj, r_lens, npoints=40
):
    theta_i = np.arctan((r_obj - r_lens) / z_obj)

    n_lens = parabolic_profile_index(n_0, pitch, length, r_lens)
    theta_lens = np.arcsin(np.sin(theta_i) / n_lens)

    z, r = meridional_curve(
        n_0, pitch, length, r_lens, theta_lens, npoints=npoints - 2
    )

    z = np.insert(z, 0, z_obj)
    r = np.insert(r, 0, r_obj)

    z_img = image_distance(n_0, pitch, length, z_obj)
    mag = image_mag(n_0, pitch, length, z_obj)
    z = np.insert(z, -1, length + z_img)
    r = np.insert(r, -1, mag * r_obj)

    return z, r


__all__ = (
    "ABCD",
    "BFL",
    "EFL",
    "FFL",
    "NA",
    "cardinal_points",
    "full_meridional_curve",
    "gradient",
    "hyperbolic_secant_profile_index",
    "image_distance",
    "image_mag",
    "max_angle",
    "meridional_curve",
    "parabolic_profile_index",
    "period",
)
