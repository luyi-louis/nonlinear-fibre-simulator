"""MIT-licensed paraxial mirror and thin-lens compatibility classes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .paraxial import ParaxialElement


class Mirror(ParaxialElement):
    """A paraxial spherical mirror."""

    def __init__(self, z=0, h=1, R=np.inf, color="purple"):
        super().__init__(z=z, h=h, color=color)
        self.R = R
        self.ABCD = np.array([[1, 0], [2 / R, 1]], dtype=float)

    def __str__(self):
        return "Mirror z=%.3f h=%.3f R=%.3f" % (
            self.z,
            self.h,
            self.R,
        )

    def __repr__(self):
        return "Mirror(z=%f, h=%f, R=%f)" % (self.z, self.h, self.R)

    def draw(self):
        plt.plot([self.z, self.z], [-self.h, self.h], color=self.color)


class ThinLens(ParaxialElement):
    """A paraxial thin lens."""

    def __init__(self, z=0, h=1, f=10, width=0.2, color="blue"):
        super().__init__(z=z, h=h, color=color)
        self.f = f
        self.width = width
        self.ABCD = np.array([[1, 0], [-1 / f, 1]], dtype=float)

    def __str__(self):
        return "ThinLens z=%.3f h=%.3f f=%.3f" % (
            self.z,
            self.h,
            self.f,
        )

    def __repr__(self):
        return "ThinLens(z=%f, h=%f, f=%f)" % (self.z, self.h, self.f)

    def draw(self):
        w = self.h * self.width
        plt.plot([self.z, self.z], [-self.h, self.h], color=self.color)
        if self.f > 0:
            plt.plot(
                [self.z - w, self.z, self.z + w],
                [self.h - w, self.h, self.h - w],
                color=self.color,
            )
            plt.plot(
                [self.z - w, self.z, self.z + w],
                [-self.h + w, -self.h, -self.h + w],
                color=self.color,
            )
        else:
            plt.plot(
                [self.z - w, self.z, self.z + w],
                [self.h + w, self.h, self.h + w],
                color=self.color,
            )
            plt.plot(
                [self.z - w, self.z, self.z + w],
                [-self.h - w, -self.h, -self.h - w],
                color=self.color,
            )


__all__ = ("Mirror", "ThinLens")
