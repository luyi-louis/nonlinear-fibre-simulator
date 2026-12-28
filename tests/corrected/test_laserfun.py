"""Each correction of laserfun against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import contextlib
import io
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fibre_simulator.compat import laserfun as lf
from fibre_simulator.compat.laserfun import propagation
from fibre_simulator.corrected import laserfun as fixed
from tests.theory import course_solutions as course

C, H = 299792.458, 6.62607015e-34  # nm/ps, J s
OWNERS = (lf, propagation, lf.Pulse, lf.Fiber, lf.PulseData)
T0 = 0.2 / 2 / np.sqrt(np.log(2))
SECH = 2 * np.arccosh(np.sqrt(2))


def solve(pulse, fiber, **k):
    return lf.NLSE(pulse, fiber, **{"nsaves": 11, "print_status": False, "shock": False, "reload_fiber": True, **k})


def fibre(length, dispersion=None, loss=None, **k):
    f = lf.Fiber(length, 1550, **k)
    if dispersion:
        f.set_dispersion_function(dispersion)
    if loss:
        f.set_alpha_function(loss)
    return f


def photons(pulse, aw):
    return abs(aw) ** 2 / (pulse.df_THz * 1e12) / (H * pulse.f_THz * 1e12)


class Corrections(unittest.TestCase):
    def setUp(self):
        self.before = [dict(vars(o)) for o in OWNERS]
        warnings.simplefilter("ignore")

    def tearDown(self):
        self.assertEqual(self.before, [dict(vars(o)) for o in OWNERS])
        plt.close("all")

    def check(self, name, value, exact, tolerance, wrong):
        """Right with all the corrections and with this one alone; without it, the ``wrong`` value, which is also the port's."""
        for options in ({}, {"only": {name}}):
            with self.subTest(options), fixed.corrections.applied(**options):
                np.testing.assert_allclose(value(), exact, rtol=tolerance)
        with fixed.corrections.applied(without={name}):
            left_out = value()
        port = value()
        for found in (left_out, port):
            np.testing.assert_allclose(found, wrong, rtol=1e-2)
            self.assertGreater(np.max(abs(np.asarray(found) / exact - 1)), 1.5 * tolerance)

    def test_dispersion_and_loss_that_change_with_distance(self):
        gaussian = lambda: lf.Pulse("gaussian", 1550, 0.2, 20, npts=2**10)
        exact = 0.2 * course.width_factor(0.1 / T0**2)
        lost = lambda r: -10 * np.log10(np.sum(abs(r.AT[-1]) ** 2) / np.sum(abs(r.AT[0]) ** 2))
        cases = (("loss 0 to 2 dB/cm over 1 cm", lambda: lost(solve(gaussian(), fibre(0.01, loss=lambda z: 2e4 * z), integrator="dopri5")), 1.0, 2.0),
                 ("beta2 to zero", lambda: solve(gaussian(), fibre(10, lambda z: [-0.02 * (1 - z / 10)])).pulse_out.calc_width(), exact, 0.2003),
                 ("two opposite sections", lambda: solve(gaussian(), fibre(10, lambda z: [-0.02 if z < 5 else 0.02])).pulse_out.calc_width(), 0.2, 2.7799))
        for title, value, right, wrong in cases:
            with self.subTest(title):
                self.check("varying-fibre", value, right, 2e-3, wrong)

    def test_soliton_kept_by_a_dispersion_that_falls_like_the_power(self):
        """Loss 3 dB/m, beta2 falling at the same rate, nonlinearity on: the whole field, exact with zeta = effective length."""
        t0, b2, gamma, a = 0.1, -0.02, 0.1, course.loss_per_metre(3000)

        def error():
            p = lf.Pulse("sech", 1550, t0 * SECH, 8, power=course.soliton_power(1, b2, gamma, t0), npts=2**10)
            r = solve(p, fibre(2, lambda z: [b2 * np.exp(-a * z)], gamma_W_m=gamma, loss_dB_per_m=3), nsaves=21, atol=1e-9, rtol=1e-9, integrator="dopri5")
            exact = np.exp(-a) * np.conj(course.soliton(p.t_ps, t0, b2, gamma, course.effective_length(a, 2)))  # sqrt of exp(-2 a)
            return np.max(abs(r.AT[-1] - exact)) / np.max(abs(exact))

        with fixed.corrections.applied(only={"varying-fibre"}):
            self.assertLess(error(), 1e-5)
        with fixed.corrections.applied(without={"varying-fibre"}):
            self.assertGreater(error(), 0.1)

    def test_a_uniform_fibre_gives_the_field_of_the_port(self):
        p = lf.Pulse("sech", 1550, 0.1, 5, npts=2**9, power=100)
        f = lf.Fiber(0.1, 1550, dispersion=[-0.02, 1e-4], gamma_W_m=0.1, loss_dB_per_m=1)
        for options in ({"raman": True}, {"raman": True, "shock": True}, {"custom_raman": (0.2, 0.012, 0.03), "raman": True}):
            options.update(integrator="dopri5", atol=1e-9, rtol=1e-9)
            port = solve(p, f, **options).AT
            with self.subTest(options), fixed.corrections.applied(only={"varying-fibre"}):
                self.assertLess(np.max(abs(solve(p, f, **options).AT - port)), 1e-6 * np.max(abs(port)))

    def test_noise(self):
        def added(kind, start):
            np.random.seed(3)
            p, total = lf.Pulse("sech", 1550, 0.2, 10, npts=2**11), 0
            for _ in range(40):
                p.aw = first = np.sqrt(start * H * p.f_THz * 1e12 * p.df_THz * 1e12)
                p.add_noise(kind)
                total += np.mean(photons(p, p.aw - first)) / 40
            return total

        for kind, start, exact in (("one_photon_freq", 0, 1), ("sqrt_N_freq", 1e4, 100)):
            with self.subTest(kind):
                with fixed.corrections.applied(only={"noise"}):
                    self.assertAlmostEqual(added(kind, start) / exact, 1, delta=0.03)
                self.assertLess(added(kind, start), 1e-30)
        wide = lf.Pulse("sech", 1550, 0.01, 2, npts=2**12)  # reaches f < 0
        with fixed.corrections.applied(only={"noise"}):
            for kind in ("one_photon_freq", "sqrt_N_freq"):
                before = wide.aw.copy()
                wide.add_noise(kind)
                self.assertTrue(np.all(np.isfinite(wide.aw)) and np.all(wide.aw[wide.f_THz <= 0] == before[wide.f_THz <= 0]))
            with self.assertRaises(ValueError):
                wide.add_noise("typo")

    def test_speed_of_light(self):
        p, wl = lf.Pulse("sech", 1550, 0.1, 10, npts=2**11), np.arange(900.0, 3400.0)
        k, q = p.npts // 2, lf.Pulse("gaussian", 1550, 0.05, 2, npts=2**10, epp=1e-10)

        def back(kind, table):
            b = lf.Fiber(1, 1550, kind, [wl, table]).get_B(p)
            return -2 * np.pi * C / 1550**2 * 1e3 * (b[k + 1] - 2 * b[k] + b[k - 1]) / p.v_THz[k + 1] ** 2

        def energy(units):
            with contextlib.redirect_stdout(io.StringIO()):
                s = q.psd(units, 1)
            s = 10 ** (s / 10) if "dB" in units else s
            return np.sum(s * C / q.f_THz**2) * q.df_THz * 1e9  # pJ

        line = 1 + 0.06 * (wl - 1550)  # D, ps/(nm km)
        n = 1.45 - 1e-12 * C * ((1 - 0.06 * 1550) * (wl * np.log(wl) - wl) + 0.06 * wl**2 / 2)  # n'' = -c D / wavelength
        self.check("light-speed", lambda: back("D", line), 1.0, 3e-4, 1.0651)
        self.check("light-speed", lambda: back("n", n), 1.0, 1e-3, 1.0651)
        for units in ("mW/nm", "dBm/nm"):
            self.check("light-speed", lambda: energy(units), 100.0, 1e-5, 100.0692)

    def test_grid_of_the_self_steepening_factor(self):
        """Continuous wave: at the carrier the factor is 1, hence gamma P z = 100 rad; the port adds half a line, 0.5 THz in 193."""
        p = lf.Pulse("sech", 1550, 0.1, 1, npts=2**8)
        p.at = np.ones(p.npts)
        phase = lambda: np.unwrap(np.angle(solve(p, lf.Fiber(1, 1550, gamma_W_m=100), nsaves=101, shock=True, reload_fiber=False, integrator="dopri5", atol=1e-10, rtol=1e-10).AT[:, 9]))[-1]
        self.check("shock-grid", phase, 100.0, 1e-6, 100 * (1 + 0.5 * 256 / 255 / p.centerfrequency_THz))

    def test_chirp_about_another_frequency(self):
        def moments():
            p = lf.Pulse("gaussian", 1550, 0.2, 20, npts=2**12)
            p.chirp_pulse_W(0.02, w0_THz=p.w0_THz + 5)
            return p.calc_width(), np.sum(p.t_ps * p.it) / np.sum(p.it)

        with fixed.corrections.applied(only={"chirp-frequency"}):
            np.testing.assert_allclose(moments(), (0.2 * course.width_factor(0.02 / T0**2), -0.02 * 5), rtol=1e-3)
        for block in (contextlib.nullcontext(), fixed.corrections.applied(without={"chirp-frequency"})):
            with block, self.assertRaises(AttributeError):
                moments()

    def test_frog_is_at_the_second_harmonic(self):
        p = lf.Pulse("gaussian", 1550, 0.1, 4, npts=2**9)

        def mean(kind="frog", axis="frequency"):
            _, y, _, s = p.spectrogram(kind, time_steps=41, wavelength_or_frequency=axis)
            y = y if axis == "frequency" else y.T
            return np.sum(y * s**2) / np.sum(s**2)

        self.check("frog-axis", mean, 2 * C / 1550, 1e-9, C / 1550)
        with fixed.corrections.applied():
            self.assertAlmostEqual(mean("xfrog") * 1550 / C, 1, 9)
            self.assertAlmostEqual(mean(axis="wavelength") / 775, 1, 2)
        self.assertAlmostEqual(p.center_wavelength_nm, 1550, 9)

    def test_unit_of_the_time_axis(self):
        r = solve(lf.Pulse("sech", 1550, 0.1, 4, npts=2**8, epp=1e-10), lf.Fiber(0.001), nsaves=2)

        def power():
            """Average power, mW, from the plotted curve and the unit written on its axis."""
            axis = r.plot(units="mW/THz", rep_rate=1e8, show=False)[1][0, 1]
            t, p = axis.lines[0].get_data()
            return np.sum(p) * (t[1] - t[0]) * {"mW/sec": 1e-12, "mW/ps": 1}[axis.get_ylabel().split("(")[1][:-1]]

        self.check("time-label", power, 10.0, 1e-6, 1e-11)


if __name__ == "__main__":
    unittest.main()
