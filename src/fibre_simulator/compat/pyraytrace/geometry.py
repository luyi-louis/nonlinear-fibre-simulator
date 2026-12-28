"""MIT-licensed ``Plane`` and ``Ray`` ports from pinned ``pyraytrace``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class Plane:
    """A plane used as an optical surface."""

    def __init__(self, xyz=(0, 0, 0), uvw=(0, 0, 1)):
        self.xyz = np.array(xyz)
        self.uvw = np.array(uvw)
        self.D = -np.dot(xyz, uvw)

    def __str__(self):
        a = "xyz=[%.3f,%.3f,%.3f]" % (
            self.xyz[0],
            self.xyz[1],
            self.xyz[2],
        )
        b = "uvw=[%.3f,%.3f,%.3f]" % (
            self.uvw[0],
            self.uvw[1],
            self.uvw[2],
        )
        length = np.dot(self.uvw, self.uvw)
        return a + ", " + b + " norm=%.4f" % length + " D=%f" % self.D

    def __repr__(self):
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "[%f,%f,%f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return "Plane(" + a + ", " + b + ")"

    def draw_zy(self, ymin=0, ymax=1, zmin=0, zmax=1):
        if self.uvw[2] != 0:
            ymn = ymin
            ymx = ymax
            zmn = -(self.D + self.uvw[1] * ymin) / self.uvw[2]
            zmx = -(self.D + self.uvw[1] * ymax) / self.uvw[2]
            zmn = max(zmin, zmn)
            zmx = min(zmax, zmx)
            print(
                "   zy=(%.2f,%.2f), zy=(%.2f,%.2f)"
                % (zmn, ymn, zmx, ymx)
            )
            plt.plot([zmn, zmx], [ymn, ymx], "k")
            return

        if self.uvw[1] != 0:
            ymn = -(self.D + self.uvw[2] * zmin) / self.uvw[1]
            ymx = -(self.D + self.uvw[2] * zmax) / self.uvw[1]
            ymn = max(ymn, ymin)
            ymx = min(ymx, ymax)
            zmn = zmin
            zmx = zmax
            print(
                "   zy=(%.2f,%.2f), zy=(%.2f,%.2f)"
                % (zmn, ymn, zmx, ymx)
            )
            plt.plot([zmn, zmx], [ymn, ymx], "k")

    def distance(self, ray):
        cos_angle = np.dot(ray.uvw, self.uvw)
        if abs(cos_angle) < 1e-8:
            return np.inf

        return -(np.dot(ray.xyz, self.uvw) + self.D) / cos_angle

    def is_in_plane(self, point):
        dist = abs(np.dot(point, self.uvw) + self.D)
        return dist < 1e-6


class Ray:
    """A 3D ray represented by origin and direction cosines."""

    def __init__(self, xyz=(0, 0, 0), uvw=(0, 0, 1)):
        self.xyz = np.array(xyz)
        self.uvw = np.array(uvw)

    def __str__(self):
        a = "xyz=[%.3f,%.3f,%.3f]" % (
            self.xyz[0],
            self.xyz[1],
            self.xyz[2],
        )
        b = "uvw=[%.3f,%.3f,%.3f]" % (
            self.uvw[0],
            self.uvw[1],
            self.uvw[2],
        )
        length = np.dot(self.uvw, self.uvw)
        return a + ", " + b + " norm=%.4f" % length

    def __repr__(self):
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "[%f,%f,%f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return "Ray(" + a + ", " + b + ")"

    def reflect_from_plane(self, plane):
        a = np.dot(self.uvw, plane.uvw)
        out = self.uvw - 2 * a * plane.uvw
        self.uvw = out

    def move(self, d, draw_zy=False):
        dest = self.xyz + d * self.uvw
        if draw_zy:
            plt.plot(
                [self.xyz[2], dest[2]],
                [self.xyz[1], dest[1]],
                "b",
            )
        self.xyz = dest


__all__ = ("Plane", "Ray")
