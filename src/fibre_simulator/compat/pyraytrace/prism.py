"""Three-face prism faithful to geometric ``pyraytrace`` 0.1.0."""

from __future__ import annotations

import numpy as np

from .refraction import refract


class Prism:
    def __init__(self, A, B, C, n):
        self.A = A
        self.B = B
        self.C = C
        self.n = n

    def __str__(self):
        return (
            self.A.__str__()
            + "\n"
            + self.B.__str__()
            + "\n"
            + self.C.__str__()
        )

    def __repr__(self):
        return self.A.__repl__() + self.B.__repl__() + self.C.__repl__()

    def draw_zy(self, ymin=0, ymax=1, zmin=0, zmax=1):
        self.A.draw_zy(ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)
        self.B.draw_zy(ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)
        self.C.draw_zy(ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)

    def unit_normal_at(self, point):
        if self.A.is_in_plane(point):
            return self.A.uvw
        if self.B.is_in_plane(point):
            return self.B.uvw
        if self.C.is_in_plane(point):
            return self.C.uvw
        return np.array([0, 0, 0])

    def distance(self, ray):
        d1 = self.A.distance(ray)
        d2 = self.B.distance(ray)
        d3 = self.C.distance(ray)
        dd = np.array([d1, d2, d3])
        np.place(dd, dd <= 1e-6, 999)
        return min(dd)

    def refract(self, ray, outside):
        normal = self.unit_normal_at(ray.xyz)
        if outside:
            return refract(ray.uvw, normal, 1, self.n)
        return refract(ray.uvw, normal, self.n, 1)


__all__ = ("Prism",)
