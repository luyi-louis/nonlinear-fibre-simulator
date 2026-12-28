"""The correction of pyspeckle against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import math
import unittest

import numpy as np

from fibre_simulator.compat import pyspeckle
from fibre_simulator.corrected import pyspeckle as fixed
from tests.theory import modes_solutions as ms

SHAPE, PHASORS = (128, 128), math.pi * 64**2


def image(seed, polarisation):
    np.random.seed(seed)
    return pyspeckle.create_exponential(SHAPE, 1, polarization=polarisation)


def contrasts(polarisation, draws=400):
    images = (image(seed, polarisation) for seed in range(draws))
    return np.array([np.std(i) / np.mean(i) for i in images])


class Pyspeckle(unittest.TestCase):
    def test_polarisation_mix(self):
        """sqrt((1 + P^2)/2), within 4 standard errors of 400 draws.  Without the correction P = 0 is off by more."""
        before = image(3, 0)
        for asked in (0.5, 0):
            with fixed.corrections.applied():
                found = contrasts(asked)
            self.assertLess(abs(np.mean(found) - ms.speckle_contrast(asked, PHASORS)), np.std(found, ddof=1) / 5)
        with fixed.corrections.applied(without={"polarisation-mix"}):
            found = contrasts(0)
        self.assertGreater(np.mean(found) - ms.speckle_contrast(0, PHASORS), np.std(found, ddof=1) / 5)
        self.assertTrue(np.array_equal(image(3, 0), before))

    def test_mix_without_statistics(self):
        """Exact for one draw: with P = 0 the image is the plain sum of the two patterns, here from the same random numbers."""
        y, x = np.ogrid[:32, :32]
        mask = (np.hypot(x - 15.5, y - 15.5) <= 16).astype(float)
        rng = np.random.RandomState(7)
        parts = [abs(np.fft.fftshift(np.fft.fft2(np.exp(2j * np.pi * rng.rand(32, 32)) * mask))) ** 2 for _ in range(2)]

        def deviation(polarisation):
            exact = (1 + polarisation) * parts[0] + (1 - polarisation) * parts[1]
            np.random.seed(7)
            return np.max(abs(pyspeckle.create_from_aperture(mask, (32, 32), polarization=polarisation) - exact / exact.max()))

        for polarisation in (0, 0.3, 0.8):
            with fixed.corrections.applied():
                self.assertLess(deviation(polarisation), 1e-12)
            with fixed.corrections.applied(without={"polarisation-mix"}):
                self.assertGreater(deviation(polarisation), 1e-4)

    def test_polarised_pattern_is_untouched(self):
        before = image(5, 1)
        with fixed.corrections.applied():
            self.assertTrue(np.array_equal(image(5, 1), before))


if __name__ == "__main__":
    unittest.main()
