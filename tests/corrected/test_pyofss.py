"""Each correction of pyofss 0.9 against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import contextlib
import io
import unittest

import numpy as np

from fibre_simulator.compat import pyofss
from fibre_simulator.compat.pyofss import amplifier, linearity, nonlinearity, solver
from fibre_simulator.corrected import pyofss as fixed

W0 = 2 * np.pi * 193.1
T0, TAU1, TAU2, FR = 0.050, 0.0122, 0.032, 0.18  # ps
OWNERS = (nonlinearity.Nonlinearity, amplifier.Amplifier, linearity.Linearity, solver.Solver)
power = lambda a: abs(a) ** 2


def domain(window, points, channels=1):
    return pyofss.Domain(1, points, window, W0 / (2 * np.pi), channels)


def centre(x, field):
    return np.sum(x * power(field)) / np.sum(power(field))


def raman_shift(phase):
    """Mean frequency (rad/ps) of a Gaussian pulse without dispersion after ``phase`` rad at its peak."""
    w = np.linspace(0, 40 / T0, 200001)
    h = (TAU1**2 + TAU2**2) / (TAU2**2 + TAU1**2 * (1 + 1j * w * TAU2) ** 2)
    P = np.sqrt(np.pi) * T0 * np.exp(-(w * T0) ** 2 / 4)  # peak 1
    return phase * FR * np.sum(w * P**2 * h.imag) * (w[1] - w[0]) / np.pi / (np.sqrt(np.pi) * T0)


class Corrections(unittest.TestCase):
    def setUp(self):
        self.before = [dict(vars(o)) for o in OWNERS]

    def tearDown(self):
        self.assertEqual(self.before, [dict(vars(o)) for o in OWNERS])

    def both(self, name, value, *others):
        """The value with every correction, without this one, and by the port."""
        def quiet():
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                return value()

        with fixed.corrections.applied():
            right = quiet()
        with fixed.corrections.applied(only={name, *others}):
            np.testing.assert_allclose(quiet(), right, rtol=1e-9)
        with fixed.corrections.applied(without={name}):
            wrong = self.attempt(quiet)
        return right, wrong, self.attempt(quiet)

    @staticmethod
    def attempt(f):
        try:
            return f()
        except TypeError:
            return "stops"

    def pulse(self, phase=4.0, peak=1000.0, window=2.0, points=2048, **options):
        d = domain(window, points)
        A = np.sqrt(peak) * np.exp(-((d.t - window / 2) ** 2) / (2 * T0**2)) + 0j
        gamma = options.pop("gamma", 1.0)
        return d, pyofss.Fibre(length=phase / gamma / peak, gamma=gamma, total_steps=400, **options)(d, A)

    def frequency(self, **options):
        d, A = self.pulse(window=10.24, points=4096, **options)
        S = pyofss.spectral_power(A)
        return np.sum((d.omega - W0) * S) / np.sum(S)

    def test_raman_weight(self):
        right, wrong, original = self.both("raman-weight", lambda: self.frequency(use_all=True))
        self.assertAlmostEqual(right / raman_shift(4), 1, delta=2e-3)
        np.testing.assert_allclose((wrong, original), right / 10.24, rtol=1e-3)  # the window in ps

    def test_raman_time(self):
        # <w> = -T_R phase int P'^2 dt / int P dt = -T_R phase / (sqrt(2) T0^2) for a Gaussian pulse of peak 1
        right, wrong, original = self.both("raman-time", lambda: self.frequency(raman_scattering=True, rs_factor=3e-3))
        self.assertAlmostEqual(right / (-3e-3 * 4 / (np.sqrt(2) * T0**2)), 1, delta=1e-3)
        self.assertEqual((wrong, original), ("stops", "stops"))

    def test_shock_with_raman(self):
        exact = 3 * 4 / (2 * np.sqrt(2) * W0)  # delay of the centre, ps

        def delay():
            d, A = self.pulse(gamma=10.0, self_steepening=True, raman_scattering=True, rs_factor=0.0)
            return centre(d.t - 1, A)

        right, wrong, original = self.both("shock-with-raman", delay, "raman-time")
        self.assertAlmostEqual(right / exact, 1, delta=1e-4)
        self.assertLess(abs(wrong / exact), .1)
        self.assertEqual(original, "stops")

    def test_shock_split_step(self):
        exact = 3 * 4 / (2 * np.sqrt(2) * W0)
        for options in ({}, {"use_all": True, "f_R": 0.0}):
            with self.subTest(options):
                def delay():
                    d, A = self.pulse(self_steepening=True, method="ss_simple", **options)
                    return centre(d.t - 1, A)

                right, wrong, original = self.both("shock-split-step", delay)
                self.assertAlmostEqual(right / exact, 1, delta=1e-3)
                for value in (wrong, original):
                    self.assertFalse(abs(value / exact - 1) < .2)  # nan, or another delay

    def test_amplifier_power(self):
        d = domain(10.0, 256)
        right, wrong, original = self.both("amplifier-power", lambda: np.mean(power(pyofss.Amplifier(power=5e-3)(d, 0.01 * np.exp(1j * d.t)))))
        np.testing.assert_allclose((right, wrong, original), (5e-3, 1e-4, 1e-4), rtol=1e-12)

    def test_linear_cache(self):
        def width():
            fibre = pyofss.Fibre(length=1.0, beta=[0, 0, 4.0], total_steps=2)
            for window in (60.0, 120.0):
                d = domain(window, 2048)
                A = fibre(d, np.exp(-((d.t - window / 2) ** 2) / 2) + 0j)
            return np.sqrt(2 * np.sum((d.t - 60) ** 2 * power(A)) / np.sum(power(A)))

        right, wrong, original = self.both("linear-cache", width)
        self.assertAlmostEqual(right, np.sqrt(17), places=6)
        self.assertGreater(min(wrong, original), 10)

    def test_wdm_loss(self):
        d = domain(10.0, 64, 2)
        fibre = lambda: pyofss.Fibre(length=1.0, sim_type="wdm", alpha=[0.1, 0.2], gamma=[0.0, 0.0])(d, np.ones((2, 64), complex))
        right, wrong, original = self.both("wdm-loss", lambda: power(fibre())[:, 0])
        np.testing.assert_allclose(right, np.exp([-0.1, -0.2]), rtol=1e-12)
        self.assertEqual((wrong, original), ("stops", "stops"))

    def test_embedded_methods(self):
        f, exact = lambda a, z: 3 * np.exp(-4 * z) - 2 * a, 2.5 * np.exp(-1.0) - 1.5 * np.exp(-2.0)

        def orders(name):
            errors, estimates = [], []
            for n in (32, 64):
                a, first = 1.0, None
                for i in range(n):
                    a, coarse = solver.Solver(name, f)(a, i * .5 / n, .5 / n)
                    first = first or abs(a - coarse)
                errors.append(abs(a - exact)), estimates.append(first)
            return np.log2(errors[0] / errors[1]), np.log2(estimates[0] / estimates[1])

        for name, method, which, published in (("cash-karp", "ck", 0, 4), ("dormand-prince", "dp", 1, 3)):
            with self.subTest(name):
                right, wrong, original = self.both(name, lambda: orders(method)[which])
                self.assertAlmostEqual(right, 5, delta=.1)
                np.testing.assert_allclose((wrong, original), published, atol=.1)


if __name__ == "__main__":
    unittest.main()
