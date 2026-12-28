"""Base paraxial primitives from MIT-licensed ``pyraytrace``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class Ray:
    def __init__(self, y=0, nu=1):
        self.ynu = np.array([y, nu], dtype=float)

    def __str__(self):
        return "Ray y=%.3f nu=%.3f" % (self.ynu[0], self.ynu[1])

    def __repr__(self):
        return "Ray(y=%f, nu=%f)" % (self.ynu[0], self.ynu[1])

    def aim(self, z0=0, y0=0, z1=1, y1=1):
        self.ynu[0] = y0
        self.ynu[1] = (y1 - y0) / (z1 - z0)

    def aim2(self, p, q):
        self.ynu[0] = p[1]
        self.ynu[1] = (q[1] - p[1]) / (q[0] - p[0])


class ParaxialElement:
    def __init__(self, z=0, h=1, color="black"):
        self.z = z
        self.h = h
        self.ABCD = np.array([[1, 0], [0, 1]], dtype=float)
        self.color = color

    def __str__(self):
        return "ParaxialElement z=%.3f, h=%.3f" % (self.z, self.h)

    def __repr__(self):
        return "ParaxialElement(z=%f, h=%f)" % (self.z, self.h)

    def draw(self):
        plt.plot([self.z, self.z], [-self.h, self.h], color=self.color)


__all__ = ["Ray", "ParaxialElement"]
