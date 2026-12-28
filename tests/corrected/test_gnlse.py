"""Each correction of gnlse-python against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import unittest

import numpy as np

from fibre_simulator.compat import gnlse
from fibre_simulator.compat.gnlse import model, visualization
from fibre_simulator.corrected import gnlse as fixed

T0, GAMMA, BETA2 = 0.050, 1.3e-3, -20e-3  # ps, 1/(W m), ps^2/m
PEAK = abs(BETA2) / (GAMMA * T0**2)
FWHM = 2 * np.log(1 + np.sqrt(2)) * T0


def solver(points, length, beta2=0.0, raman=None, tolerance=(1e-8, 1e-11), pulse=None, window=10.24, gamma=GAMMA):
    s = gnlse.GNLSESetup()
    s.resolution, s.time_window, s.wavelength, s.fiber_length, s.z_saves = points, window, 1550.0, length, 2
    s.nonlinearity, s.raman_model, s.dispersion_model = gamma, raman, gnlse.DispersionFiberFromTaylor(0, [beta2])
    s.pulse_model = pulse or gnlse.SechEnvelope(PEAK, FWHM)
    if tolerance:
        s.rtol, s.atol = tolerance
    return gnlse.GNLSE(s)


def raman_shift(length):
    """Mean frequency (THz) of a sech pulse without dispersion, whose power is frozen: overlap integral of P and h * P."""
    t1, t2, fraction = 0.0122, 0.032, 0.18
    w = np.linspace(1e-6, 40 / T0, 200001)
    h = (t1**2 + t2**2) / (t2**2 + t1**2 * (1 + 1j * w * t2) ** 2)
    P = np.pi * w * T0**2 * PEAK / np.sinh(np.pi * w * T0 / 2)
    return GAMMA * length * fraction * np.sum(w * P**2 * h.imag) * (w[1] - w[0]) / np.pi / (2 * PEAK * T0) / (2 * np.pi)


class Corrections(unittest.TestCase):
    def port(self):
        return [{k: v for k, v in vars(o).items() if callable(v)} for o in (model.GNLSE, gnlse, visualization, gnlse.CWEnvelope, gnlse.GNLSESetup)]

    def setUp(self):
        self.before = self.port()

    def tearDown(self):
        self.assertEqual(self.before, self.port())

    def both(self, name, value):
        """The value with every correction, then with all but this one."""
        with fixed.corrections.applied():
            right = value()
        with fixed.corrections.applied(without={name}):
            wrong = value()
        with fixed.corrections.applied(only={name}):
            alone = value()
        original = value()
        np.testing.assert_allclose(alone, right, rtol=.02)
        return right, wrong, original

    def test_default_tolerance(self):
        def phase(power=1e-3):
            pulse = gnlse.GaussianEnvelope(power, 1.0)
            first, last = solver(1024, 2 / (GAMMA * power), tolerance=None, pulse=pulse, window=20.0).run().At
            k = np.argmax(abs(first))
            return np.angle(last[k] / first[k])

        right, wrong, original = self.both("default-tolerance", phase)
        self.assertAlmostEqual(right, 2, delta=1e-3)
        self.assertGreater(abs(wrong - 2), .1)
        self.assertGreater(abs(original - 2), .1)

    def test_frequency_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n, t = 256, np.arange(-128, 128) * .01
        line = np.zeros(n)
        line[108] = 1  # 20 lines below the carrier, line 128
        W = 2 * np.pi * (np.arange(-n // 2, n // 2) / (n * .01) + 193.4)
        solution = gnlse.Solution(t, W, 2 * np.pi * 193.4, np.array([0, 1.0]), np.zeros((2, n)), np.array([line, line]) + 1e-6)

        def drawn():
            out = []
            for name in fixed.FREQUENCY_PLOTS:
                figure = plt.figure()
                ax = getattr(gnlse, name)(solution, ax=figure.gca()) or figure.gca()
                if ax.images:
                    left, right = ax.images[0].get_extent()[:2]
                    y = np.asarray(ax.images[0].get_array())[-1]
                    out.append(left + (np.argmax(y) + .5) * (right - left) / y.size)
                else:
                    x, y = ax.lines[-1].get_data()
                    out.append(x[np.argmax(y)])
                plt.close(figure)
            return out

        right, wrong, original = self.both("frequency-plots", drawn)
        np.testing.assert_allclose(right, -20 / 2.56, atol=.2)
        np.testing.assert_allclose(wrong, 20 / 2.56, atol=.6)
        np.testing.assert_allclose(original, wrong)

    def test_cw_noise(self):
        for n in (256, 4096):
            power = lambda: np.mean(abs(gnlse.CWEnvelope(1.0, 1e-3).A(np.zeros(n)) - 1) ** 2)
            right, wrong, original = self.both("cw-noise", power)
            np.testing.assert_allclose((right, wrong, original), (1e-3, n * 1e-3, n * 1e-3), rtol=1e-9)

    def test_time_origin(self):
        def shift(points=2048):  # 5 fs
            s = solver(points, 1.25, raman=gnlse.raman_blowwood).run()
            P = abs(s.AW[-1]) ** 2
            return np.sum((s.W - s.w_0) * P) / np.sum(P) / (2 * np.pi)

        exact = raman_shift(1.25)
        right, wrong, original = self.both("time-origin", shift)
        self.assertAlmostEqual(right / exact, 1, delta=2e-3)
        self.assertLess(wrong / exact, .8)
        self.assertLess(original / exact, .8)
        with fixed.corrections.applied():
            t = solver(2048, 1.0).t
        np.testing.assert_allclose((t[1024], t[1] - t[0]), (0, .005), atol=1e-15)

    def test_repeated_run(self):
        def ratio():
            s = solver(1024, np.pi / 2 * T0**2 / abs(BETA2), beta2=BETA2)
            s.run()
            At = s.run().At
            return np.max(abs(At[1]) ** 2) / np.max(abs(At[0]) ** 2)

        right, wrong, original = self.both("repeated-run", ratio)
        self.assertAlmostEqual(right, 1, delta=1e-6)
        self.assertLess(max(wrong, original), .5)


if __name__ == "__main__":
    unittest.main()
