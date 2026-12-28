"""Legacy geometric thin lens faithful to the pinned ``pyraytrace`` source."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class ThinLens:
    def __init__(self, focal_length, vertex, diameter=10):
        self.f = focal_length
        self.vertex = vertex
        self.diameter = diameter

    def __str__(self):
        a = "focal length = %f" % self.f
        b = "vertex = %f" % self.vertex
        c = "diameter = %f" % self.diameter
        return a + "\n" + b + "\n" + c

    def __repr__(self):
        return "ThinLens(%f, %f, diameter=%f)" % (
            self.f,
            self.vertex,
            self.diameter,
        )

    def distance(self, ray):
        z0 = ray.xyz[2]
        z1 = self.vertex
        w = ray.uvw[2]

        if w == 0:
            return np.inf
        return (z1 - z0) / w

    def refract(self, ray):
        w = ray.uvw[2]
        yf = self.f / w
        y0 = ray.xyz[1]
        return self.f / np.sqrt((yf - y0) ** 2 + self.f**2)

    def draw_zy(self):
        plt.plot(
            [self.vertex, self.vertex],
            [-self.diameter / 2, self.diameter / 2],
            ":r",
        )


__all__ = ("ThinLens",)
