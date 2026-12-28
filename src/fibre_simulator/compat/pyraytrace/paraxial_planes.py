"""Paraxial planes from MIT-licensed ``pyraytrace``."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .paraxial import ParaxialElement


class Plane(ParaxialElement):
    def __init__(self, z=0, h=1, color="black"):
        super().__init__(z=z, h=h, color=color)

    def __str__(self):
        return "Plane z=%.3f h=%.3f" % (self.z, self.h)

    def __repr__(self):
        return "Plane(z=%f, h=%f)" % (self.z, self.h)

    def draw(self):
        plt.plot([self.z, self.z], [-self.h, self.h], ":", color=self.color)


class Aperture(Plane):
    def __init__(self, z=0, h=1, D=1, width=0.3, color="black"):
        super().__init__(z=z, h=h, color=color)
        self.D = D
        self.width = width

    def __str__(self):
        return "Aperture z=%.3f h=%.3f D=%.3f width=%.3f" % (
            self.z,
            self.h,
            self.D,
            self.width,
        )

    def __repr__(self):
        return "Aperture(z=%f, h=%f, D=%f)" % (
            self.z,
            self.h,
            self.D,
        )

    def draw(self):
        r = self.D / 2
        w = self.width * self.h / 2
        plt.plot([self.z, self.z], [r, self.h], color=self.color)
        plt.plot(
            [self.z - w, self.z + w], [r, r], color=self.color
        )
        plt.plot([self.z, self.z], [-r, -self.h], color=self.color)
        plt.plot(
            [self.z - w, self.z + w], [-r, -r], color=self.color
        )


class Object(Plane):
    def __init__(self, z=0, h=1, color="red"):
        super().__init__(z=z, h=h, color=color)

    def __str__(self):
        return "Object z=%.3f h=%.3f" % (self.z, self.h)

    def __repr__(self):
        return "Object(z=%f, h=%f)" % (self.z, self.h)

    def draw(self):
        plt.annotate(
            "",
            xy=(self.z, 0),
            xytext=(self.z, self.h),
            arrowprops={"arrowstyle": "<-"},
        )


__all__ = ["Plane", "Aperture", "Object"]
