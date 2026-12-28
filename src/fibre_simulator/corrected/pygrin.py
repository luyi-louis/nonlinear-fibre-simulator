"""Corrections of pygrin 0.6.1, applied over the faithful port ``compat.pygrin``.  Lengths in mm, angles in radians."""

import numpy as np

from . import Corrections
from ..compat import pygrin
from ..compat.pygrin import model

corrections = c = Corrections("pygrin")
c.declare("acceptance-angle", "returns the numerical aperture for the angle, and its sine for the numerical aperture")
c.declare("aperture-profile", "takes the aperture of a sech index, n0 tanh(g a), although the rays are those of a parabolic rod, n0 g a")
c.declare("magnification-sign", "changes the sign of the object distance against image_distance")
c.declare("image-point-order", "inserts the image before the last point of the ray, so that the line goes back")

sech_aperture = model.max_angle  # what the port calls the angle


def aperture(n_0, pitch, length, diameter):
    if c.on("aperture-profile"):
        return n_0 * model.gradient(pitch, length) * diameter / 2  # Saleh and Teich, GRIN rod
    return sech_aperture(n_0, pitch, length, diameter)


@c.replace({"acceptance-angle", "aperture-profile"}, (model, "max_angle"), (pygrin, "max_angle"))
def _(original):
    def max_angle(n_0, pitch, length, diameter):
        sine = aperture(n_0, pitch, length, diameter)
        return np.arcsin(np.minimum(sine, 1)) if c.on("acceptance-angle") else sine

    return max_angle


@c.replace("acceptance-angle", (model, "NA"), (pygrin, "NA"))
def _(original):
    return aperture


@c.replace("magnification-sign", (model, "image_mag"), (pygrin, "image_mag"))
def _(original):
    return lambda n_0, pitch, length, s: -original(n_0, pitch, length, -s)  # 1/(cos + g n0 s sin)


@c.replace("image-point-order", (model, "full_meridional_curve"), (pygrin, "full_meridional_curve"))
def _(original):
    def full_meridional_curve(*args, **options):
        z, r = original(*args, **options)
        for a in (z, r):
            a[-2:] = a[-2:][::-1].copy()
        return z, r

    return full_meridional_curve
