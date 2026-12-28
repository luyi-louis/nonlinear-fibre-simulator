"""Each correction of pygrin against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import math
import unittest

import numpy as np

from fibre_simulator.compat import pygrin
from fibre_simulator.compat.pygrin import model
from fibre_simulator.corrected import pygrin as fixed
from tests.theory import modes_solutions as ms

N0, PITCH, LENGTH, DIAMETER = 1.6, 0.23, 4.0, 1.8
G, ROD = 2 * math.pi * PITCH / LENGTH, (N0, PITCH, LENGTH)


class Pygrin(unittest.TestCase):
    def each(self, name, found, exact, error, tolerance=1e-12):
        """``error``: the least deviation without the correction."""
        deviation = lambda: float(np.max(np.abs(np.asarray(found()) - exact)))
        before = found()
        with fixed.corrections.applied():
            self.assertLess(deviation(), tolerance)
        with fixed.corrections.applied(without={name}):
            self.assertGreater(deviation(), error)
        np.testing.assert_array_equal(found(), before)
        self.assertGreater(deviation(), error)

    def test_acceptance_angle(self):
        """The exact ray launched on the axis at this angle just touches the edge: r = sin(angle)/(n0 g)."""
        self.each("acceptance-angle", lambda: math.sin(pygrin.max_angle(*ROD, DIAMETER)) / (N0 * G), DIAMETER / 2, 0.02)
        self.each("acceptance-angle", lambda: pygrin.NA(*ROD, DIAMETER), N0 * G * DIAMETER / 2, 0.01)

    def test_acceptance_angle_alone(self):
        """Without the profile correction: the aperture of the sech index at the edge."""
        with fixed.corrections.applied(only={"acceptance-angle"}):
            self.assertAlmostEqual(pygrin.NA(*ROD, DIAMETER), ms.rod_aperture(N0, N0 / math.cosh(G * DIAMETER / 2)), 12)

    def test_aperture_profile(self):
        self.each("aperture-profile", lambda: pygrin.NA(*ROD, DIAMETER), N0 * G * DIAMETER / 2, 0.01)
        with fixed.corrections.applied():
            self.assertEqual(pygrin.max_angle(1.6, 0.5, 2.0, 4.0), math.pi / 2)  # aperture above 1: every ray
            self.assertAlmostEqual(pygrin.NA(1.6, 0.5, 2.0, 4.0), 1.6 * math.pi, 12)

    def test_magnification_sign(self):
        for distance in (1.0, 5.0, 20.0):
            exact = ms.image_through(ms.rod(N0, G, LENGTH), distance)[1]
            self.each("magnification-sign", lambda: pygrin.image_mag(*ROD, -distance), exact, 0.0001)

    def test_image_point_order(self):
        behind, size = ms.image_through(ms.rod(N0, G, LENGTH), 5)
        self.each("image-point-order", lambda: np.array(pygrin.full_meridional_curve(*ROD, -5, 0.1, 0.2))[:, -1], [LENGTH + behind, 0.1 * size], 0.01)
        with fixed.corrections.applied():
            self.assertTrue(np.all(np.diff(pygrin.full_meridional_curve(*ROD, -5, 0.1, 0.2)[0]) > 0))

    def test_restored_under_both_names(self):
        names = ("NA", "max_angle", "image_mag", "full_meridional_curve")
        original = [getattr(model, name) for name in names]
        with fixed.corrections.applied():
            for name, port in zip(names, original):
                self.assertIsNot(getattr(pygrin, name), port)
        for name, port in zip(names, original):
            self.assertIs(getattr(pygrin, name), port)
            self.assertIs(getattr(model, name), port)


if __name__ == "__main__":
    unittest.main()
