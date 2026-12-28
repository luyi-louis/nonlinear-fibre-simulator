"""Corrections of pyraytrace 0.1.0, applied over the faithful port ``compat.pyraytrace``.  Directions have a length of 1."""

import numpy as np

from . import Corrections
from ..compat.pyraytrace import lens, paraxial, paraxial_system, prism, refraction, sphere, thin_lens

corrections = c = Corrections("pyraytrace")
c.declare("snell", "uses n_t/n_i for n_i/n_t, so that rays bend the other way")
c.declare("normal-in-place", "turns the normal of the caller around, and with it the faces of a prism")
c.declare("lens-exit", "enters glass at both surfaces, and takes the index of the spheres for the one of the lens")
c.declare("lens-surface", "takes the nearest crossing of the sphere, so that a ray from beyond 2 R meets a concave surface on its far side")
c.declare("thin-lens-direction", "returns a cosine instead of a direction")
c.declare("first-element", "ignores the matrix of the first element of a paraxial system")
c.declare("prism-face", "counts the part of a plane outside the prism, and gives 999 for a miss")


@c.replace({"snell", "normal-in-place"}, (refraction, "refract"), (prism, "refract"), (sphere, "refract"))
def _(original):
    def refract(uvw, normal, ni, nt):
        normal = np.array(normal) if c.on("normal-in-place") else normal
        return original(uvw, normal, nt, ni) if c.on("snell") else original(uvw, normal, ni, nt)  # the vector form is right

    return refract


@c.replace("lens-exit", (lens.Lens, "refract"))
def _(original):
    def refract(self, ray, which_surface):
        first = which_surface == 1
        normal = (self.surface1 if first else self.surface2).unit_normal_at(ray.xyz)
        return refraction.refract(ray.uvw, normal, *((1, self.refractive_index) if first else (self.refractive_index, 1)))

    return refract


def crossings(self):
    """For each surface, the crossing that is on the lens: 1 (centre behind the vertex, R > 0) or 2 (R < 0).  The centres
    are |thickness + R2 - R1| apart, whatever the axis.  None when no signs or two pairs of signs fit: the nearest, as in the port."""
    apart, t = np.linalg.norm(np.subtract(self.surface2.xyz, self.surface1.xyz)), self.thickness
    signed = lambda ball: ((1, abs(ball.radius)), (2, -abs(ball.radius)))
    fit = [(i, j) for i, a in signed(self.surface1) for j, b in signed(self.surface2) if abs(abs(t + b - a) - apart) < 1e-3 * t]
    return fit[0] if len(fit) == 1 else (None, None)


@c.replace("lens-surface", (lens.Lens, "distance"))
def _(original):
    def distance(self, ray, which_surface):
        ball, number = (self.surface1, crossings(self)[0]) if which_surface == 1 else (self.surface2, crossings(self)[1])
        if number is None:
            return original(self, ray, which_surface)
        gap = ray.xyz - ball.xyz
        b, square = ray.uvw @ gap, (ray.uvw @ gap) ** 2 - gap @ gap + ball.radius**2
        d = -b + np.sqrt(square) * (-1 if number == 1 else 1) if square >= 0 else np.inf
        return d if d > 1e-6 else np.inf

    return distance


@c.replace("lens-surface", (lens.Lens, "draw_zy"))
def _(original):
    def draw_zy(self):
        first, second = crossings(self)
        self.surface1.draw_zy(side="right" if first == 2 else "left")
        self.surface2.draw_zy(side="left" if second == 1 else "right")

    return draw_zy


@c.replace("thin-lens-direction", (thin_lens.ThinLens, "refract"))
def _(original):
    def refract(self, ray):
        out = ray.uvw / abs(ray.uvw[2])
        out[:2] -= ray.xyz[:2] / self.f  # parallel rays meet in the focal plane
        return out / np.linalg.norm(out)

    return refract


@c.replace("first-element", (paraxial_system.ParaxialSystem, "draw_ray_through_system"))
def _(original):
    def draw_ray_through_system(self, ray, color="black"):
        bent = paraxial.Ray(*(self.elements[0].ABCD @ ray.ynu)) if self.elements else ray
        return original(self, bent, color)

    return draw_ray_through_system


@c.replace("prism-face", (prism.Prism, "distance"))
def _(original):
    def distance(self, ray):
        """Normals point outwards, as in the documentation of version 0.2.0."""
        faces, found = (self.A, self.B, self.C), [np.inf]
        for face in faces:
            d = face.distance(ray)
            if 1e-6 < d < np.inf and all((ray.xyz + d * ray.uvw) @ other.uvw + other.D < 1e-6 for other in faces if other is not face):
                found.append(d)
        return min(found)

    return distance
