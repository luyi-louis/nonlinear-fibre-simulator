"""Thick-lens surface container faithful to geometric ``pyraytrace``."""

from __future__ import annotations


class Lens:
    def __init__(self, surface1, surface2, refractive_index, thickness):
        self.surface1 = surface1
        self.surface2 = surface2
        self.refractive_index = refractive_index
        self.thickness = thickness

    def __str__(self):
        a = str(self.surface1)
        b = str(self.surface2)
        c = "refractive index = %f" % self.refractive_index
        d = "thickness = %f" % self.thickness
        return a + "\n" + b + "\n" + c + "\n" + d

    def __repr__(self):
        a = repr(self.surface1)
        b = repr(self.surface2)
        c = ", %f, %f)" % (self.refractive_index, self.thickness)
        return "Lens(" + a + "," + b + c

    def distance(self, ray, which_surface):
        if which_surface == 1:
            return self.surface1.distance(ray)
        return self.surface2.distance(ray)

    def refract(self, ray, which_surface):
        if which_surface == 1:
            return self.surface1.refract(ray, 1 / self.refractive_index)
        return self.surface2.refract(ray, self.refractive_index)

    def draw_zy(self):
        self.surface1.draw_zy(side="left")
        self.surface2.draw_zy(side="right")


__all__ = ("Lens",)
