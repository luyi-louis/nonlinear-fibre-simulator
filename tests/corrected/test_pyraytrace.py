"""Each correction of pyraytrace against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import math
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fibre_simulator.compat.pyraytrace import geometry, lens, paraxial, paraxial_optics, paraxial_planes, paraxial_system, prism, refraction, sphere, thin_lens
from fibre_simulator.corrected import pyraytrace as fixed
from tests.theory import modes_solutions as ms

AXIS = (0, 0, 1.0)


def bend(angle, before, after):
    out = refraction.refract(np.array([0, math.sin(angle), math.cos(angle)]), np.array(AXIS), before, after)
    return math.atan2(out[1], out[2])


def glass(r1, r2, thickness=5.0, index=1.5):
    """Radii positive when the centre is behind the surface."""
    return lens.Lens(sphere.Sphere((0, 0, r1), abs(r1)), sphere.Sphere((0, 0, thickness + r2), abs(r2)), index, thickness)


def focus(r1, r2, start=-20.0, height=1e-3):
    """Where a ray parallel to the axis crosses it, from the first vertex."""
    block, ray = glass(r1, r2), geometry.Ray((0, height, start), AXIS)
    for surface in (1, 2):
        ray.move(block.distance(ray, surface))
        ray.uvw = block.refract(ray, surface)
    return ray.xyz[2] - ray.xyz[1] * ray.uvw[2] / ray.uvw[1] if ray.uvw[1] else np.inf


def lensmaker(r1, r2, thickness=5.0, index=1.5):
    matrix, power = ms.thick_lens(index, r1, r2, thickness)
    return thickness + matrix[0, 0] / power


def wedge(apex=math.radians(60), index=1.5):
    left = geometry.Plane((0, 0, 0), np.array([0, math.sin(apex / 2), -math.cos(apex / 2)]))
    right = geometry.Plane((0, 0, 0), np.array([0, math.sin(apex / 2), math.cos(apex / 2)]))
    return prism.Prism(left, right, geometry.Plane((0, -10.0, 0), np.array([0, -1.0, 0])), index)


def through_prism(incidence, apex=math.radians(60)):
    block, angle = wedge(apex), incidence - apex / 2
    ray = geometry.Ray((0, -5.0, -5 * math.tan(apex / 2)), (0, math.sin(angle), math.cos(angle)))
    ray.uvw = block.refract(ray, True)
    ray.move(block.distance(ray))
    out = block.refract(ray, False)
    return angle - math.atan2(out[1], out[2])


def drawn(draw):
    figure = plt.figure()
    try:
        draw()
        return [line.get_xydata() for line in plt.gca().lines]
    finally:
        plt.close(figure)


def screen(elements, height, slope):
    system = paraxial_system.ParaxialSystem()
    for element in elements:
        system.append(element)
    return drawn(lambda: system.draw_ray_through_system(paraxial.Ray(height, slope)))[-1][-1, 1]


class Pyraytrace(unittest.TestCase):
    def each(self, name, found, exact, error, tolerance=1e-10):
        """``error``: the least deviation without the correction."""
        deviation = lambda: float(np.max(np.abs(np.asarray(found()) - exact)))
        before = found()
        with fixed.corrections.applied():
            self.assertLess(deviation(), tolerance)
        with fixed.corrections.applied(without={name}):
            self.assertGreater(deviation(), error)
        np.testing.assert_array_equal(found(), before)
        self.assertGreater(deviation(), error)

    def test_snell(self):
        for degrees in (10, 30, 60):
            angle = math.radians(degrees)
            self.each("snell", lambda: bend(angle, 1, 1.5), ms.refraction_angle(angle, 1, 1.5), 0.1)
        with fixed.corrections.applied():
            self.assertAlmostEqual(bend(math.radians(30), 1.5, 1), ms.refraction_angle(math.radians(30), 1.5, 1), 12)
            for incidence in ((ms.minimum_deviation(math.radians(60), 1.5) + math.radians(60)) / 2, 0.9, 1.1):
                self.assertAlmostEqual(through_prism(incidence), ms.prism_deviation(incidence, math.radians(60), 1.5), 10)

    def test_normal_in_place(self):
        """The faces of a prism keep their outward normals after a ray has gone in."""

        def normals():
            block = wedge()
            block.refract(geometry.Ray((0, -5.0, -5 * math.tan(math.radians(30))), AXIS), True)
            return np.concatenate([block.A.uvw, block.B.uvw])

        self.each("normal-in-place", normals, [0, 0.5, -math.cos(math.radians(30)), 0, 0.5, math.cos(math.radians(30))], 0.9)

    def test_lens_exit(self):
        """Lensmaker's equation for a thick lens."""
        for r1, r2 in ((50, -50), (30, -80)):
            self.each("lens-exit", lambda: focus(r1, r2), lensmaker(r1, r2), 10, 1e-5)

    def test_lens_surface(self):
        """A diverging lens diverges wherever the ray starts."""
        for r1, r2 in ((-50, 50), (-50, -200)):
            self.each("lens-surface", lambda: focus(r1, r2, -150.0), lensmaker(r1, r2), 90, 1e-4)
            with fixed.corrections.applied():
                self.assertAlmostEqual(focus(r1, r2, -20.0), focus(r1, r2, -150.0), 9)
        with fixed.corrections.applied():
            self.assertAlmostEqual(focus(50, -2), lensmaker(50, -2), 5)
            self.assertEqual(glass(-50, 50).distance(geometry.Ray((0, 60.0, -150.0), AXIS), 1), np.inf)
        for r1, r2, start in ((-50, -50, -20.0), (50, 50, -150.0)):  # equal radii: the signs are ambiguous, as good as the port
            self.each("lens-exit", lambda: focus(r1, r2, start), lensmaker(r1, r2), 10, 1e-3)
        vertices = lambda: [curve[np.argmin(abs(curve[:, 1])), 0] for curve in drawn(glass(-50, 50).draw_zy)]
        self.each("lens-surface", vertices, [0, 5], 90, 0.02)

    def test_lens_surface_any_axis(self):
        """The same lenses along y, and numbered for a ray that goes back along z: same distances as along z."""
        turn = np.array([[1, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
        for r1, r2 in ((-50, 50), (50, -50), (-50, -200)):
            for axes in (turn, np.diag([1, -1.0, -1.0])):
                along = lens.Lens(*(sphere.Sphere(axes @ ball.xyz, ball.radius) for ball in (glass(r1, r2).surface1, glass(r1, r2).surface2)), 1.5, 5.0)
                for x, y in ((0, 1.0), (0, -1.0), (1.0, 0)):
                    start = np.array([x, y, -150.0])
                    with fixed.corrections.applied():
                        self.assertAlmostEqual(along.distance(geometry.Ray(axes @ start, axes @ AXIS), 1), 150 + r1 - math.copysign(math.sqrt(r1 * r1 - 1), r1), 9)

    def test_thin_lens_direction(self):
        """An oblique ray from the object point (1, 2) mm, 30 mm before a lens of 10 mm, meets the image (-0.5, -1) mm."""

        def image():
            source, toward = np.array([1, 2, -30.0]), np.array([3, -1, 0.0])
            ray, thin = geometry.Ray(source, (toward - source) / np.linalg.norm(toward - source)), thin_lens.ThinLens(10.0, 0.0)
            ray.move(thin.distance(ray))
            return ray.xyz + thin.refract(ray) * 15 / np.broadcast_to(thin.refract(ray), 3)[2]

        self.each("thin-lens-direction", image, [-0.5, -1, 15], 1)

    def test_first_element(self):
        thin, plane = paraxial_optics.ThinLens, paraxial_planes.Plane
        self.each("first-element", lambda: screen([thin(z=0, f=40), plane(z=40)], 1.0, 0.0), 0.0, 0.9)
        exact = (ms.gap(50) @ ms.thin_lens(25) @ ms.gap(90) @ ms.thin_lens(40) @ [1.0, 0.02])[0]
        self.each("first-element", lambda: screen([thin(z=0, f=40), thin(z=90, f=25), plane(z=140)], 1.0, 0.02), exact, 0.1)
        ray = paraxial.Ray(1.0, 0.02)
        with fixed.corrections.applied():
            drawn(lambda: paraxial_system.ParaxialSystem().draw_ray_through_system(ray))
        self.assertEqual(ray.ynu.tolist(), [1.0, 0.02])

    def test_prism_face(self):
        """The base spans |z| < 5.8 at y = -10; beyond it a plane is not the prism."""
        steep = np.array([0, math.sin(0.6), math.cos(0.6)])
        start = np.array([0, -10.0, 1.0]) - 30 * steep  # meets the plane of a side first, outside the prism
        self.each("prism-face", lambda: wedge().distance(geometry.Ray(start, steep)), 30.0, 10)
        beside, away = geometry.Ray((0, -30.0, 9.0), (0, 1.0, 0)), geometry.Ray((0, -30.0, 0), (0, -1.0, 0))
        with fixed.corrections.applied():
            self.assertEqual((wedge().distance(beside), wedge().distance(away)), (np.inf, np.inf))
        with fixed.corrections.applied(without={"prism-face"}):
            self.assertAlmostEqual(wedge().distance(beside), 30 - 9 * math.sqrt(3), 9)
            self.assertEqual(wedge().distance(away), 999)


if __name__ == "__main__":
    unittest.main()
