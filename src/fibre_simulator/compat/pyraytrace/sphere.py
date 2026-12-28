"""Spherical surface faithful to the pinned geometric ``pyraytrace`` source."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .refraction import refract


class Sphere:
    def __init__(self, xyz=(0, 0, 0), R=1.0, n=1.0):
        self.xyz = np.array(xyz)
        self.radius = R
        self.n = n

    def __str__(self):
        a = "center=[%.3f,%.3f,%.3f]" % (
            self.xyz[0],
            self.xyz[1],
            self.xyz[2],
        )
        b = ", radius = %f" % self.radius
        return a + b

    def __repr__(self):
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        return "Sphere(" + a + ", %f" % self.radius + ")"

    def draw_zy(self, ymax=np.inf, side="both"):
        RR = np.sqrt(self.radius**2 - self.xyz[0] ** 2)
        yy = min(ymax, RR)
        y = np.linspace(-yy, yy, 50)
        r = RR**2 - (y - self.xyz[1]) ** 2
        np.place(r, r < 0, 0)
        z = np.sqrt(r)
        if side in ("both", "right"):
            plt.plot(z + self.xyz[2], y, "k")
        if side in ("both", "left"):
            plt.plot(-z + self.xyz[2], y, "k")

    def unit_normal_at(self, point):
        diff = point - self.xyz
        mag = np.sqrt(np.dot(diff, diff))
        return diff / mag

    def distance(self, ray):
        OS = ray.xyz - self.xyz
        b = 2 * np.dot(ray.uvw, OS)
        c = np.dot(OS, OS) - self.radius * self.radius

        disc = b * b - 4 * c
        if disc < 0:
            return np.inf

        disc = np.sqrt(disc)
        d1 = (-b - disc) / 2
        d2 = (-b + disc) / 2

        if d1 > 1e-6:
            return d1
        if d2 > 1e-6:
            return d2
        return np.inf

    def refract(self, ray, outside=True):
        normal = self.unit_normal_at(ray.xyz)
        if outside:
            return refract(ray.uvw, normal, 1, self.n)
        return refract(ray.uvw, normal, self.n, 1)


__all__ = ("Sphere",)
