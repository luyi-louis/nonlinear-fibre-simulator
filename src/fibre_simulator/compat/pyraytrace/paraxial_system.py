"""Paraxial system from MIT-licensed ``pyraytrace``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class ParaxialSystem:
    def __init__(self):
        self.elements = []

    def __str__(self):
        s = ""
        for e in self.elements:
            s += e.__str__() + "\n"
        return s

    def __repr__(self):
        r = ""
        for e in self.elements:
            r += e.__repr__() + "\n"
        return r

    def append(self, elem):
        self.elements.append(elem)

    def minmax(self):
        zmin = 1e6
        zmax = -1e6
        for e in self.elements:
            zmin = min(zmin, e.z)
            zmax = max(zmax, e.z)
        return zmin, zmax

    def draw_ray_through_system(self, ray, color="black"):
        z_last = None
        ynu = np.copy(ray.ynu)

        for e in self.elements:
            if z_last is not None:
                prop = np.array([[1, e.z - z_last], [0, 1]])

                ynu_next = np.matmul(prop, ynu)
                plt.plot(
                    [z_last, e.z], [ynu[0], ynu_next[0]], color=color
                )

                ynu_bent = np.matmul(e.ABCD, ynu_next)
                ynu = np.copy(ynu_bent)
            z_last = e.z

    def draw(self):
        zmin, zmax = self.minmax()

        plt.plot([zmin, zmax], [0, 0], "k")
        for e in self.elements:
            e.draw()


__all__ = ["ParaxialSystem"]
