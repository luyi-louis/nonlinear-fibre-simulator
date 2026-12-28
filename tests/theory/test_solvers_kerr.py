"""Six solvers against the exact solutions: loss, dispersion, SPM, solitons, XPM, four-wave mixing.

The limits are relative to the peak of the complex field, phase included.
"""

import unittest
from unittest import mock

import numpy as np

from tests.comparisons import propagation_adapters as adapters
from tests.theory import course_solutions as cs
from tests.theory import solver_cases as sc

LIMITS = {
    "loss": 1e-10, "dispersion 2 L_D": 1e-10, "dispersion 4 L_D": 1e-10, "chirp +2": 1e-10, "two pulses": 1e-10,
    "third order": 1e-8, "self-phase modulation": 1e-6, "self-phase modulation, shock": 1e-5,
    "self-phase modulation, loss": 1e-6, "soliton 1": 1e-6, "soliton 2": 1e-6,
    "four-wave mixing": 3e-4, "four-wave mixing, shock": 3e-4, "cross-phase modulation": 1e-5,
}
# Larger and understood: (limit, reason)
EXCEPTIONS = {
    ("laserfun", "third order"): (1e-3, "it subtracts the slope between two grid lines: early by beta3 dW^2 z/6"),
    ("laserfun", "self-phase modulation, shock"): (1e-3, "its self-steepening grid is off by up to one line"),
    ("Cornell", "four-wave mixing, shock"): (1e-3, "a floor of about 2e-10 of the pump, whatever the seed"),
    ("GMMNLSE", "soliton 2"): (1e-4, "second-order splitting, 1500 steps"),
    ("GMMNLSE", "cross-phase modulation"): (1e-4, "second-order splitting, 1500 steps"),
}


class EverySolverOnEveryExactCase(unittest.TestCase):
    def test_fields(self):
        for case, limit in LIMITS.items():
            for solver in sc.CASES[case]().solvers:
                with self.subTest(case=case, solver=solver):
                    self.assertLess(sc.verdict(solver, case), EXCEPTIONS.get((solver, case), (limit,))[0])

    def test_weak_waves_disturb_one_another_in_proportion(self):
        """What remains on four-wave mixing comes from the test, not from the solvers."""
        case = sc.four_wave_mixing(seed=0.1 * sc.SEED)
        field = np.conj(sc.SOLVERS["pyofss"](case.problem, None)[0])
        small = sc.line_deviation(field, case.exact, sc.WEAK_LINES["four-wave mixing"])
        self.assertAlmostEqual(sc.verdict("pyofss", "four-wave mixing") / small, 10, 0)

    def test_pylaserpulse_step_has_no_upper_limit(self):
        """Difference with the source: weak waves do not move the photon number, so the step grows to an eighth of the fibre.

        In one piece the error is four times the one of the other solvers, whatever the tolerance.
        """
        case = sc.four_wave_mixing(16, True)
        for tolerance in (1e-5, 1e-10):
            field = np.conj(adapters.run_pylaserpulse(case.problem, tolerance)[0])
            self.assertAlmostEqual(sc.line_deviation(field, case.exact, sc.WEAK_LINES["four-wave mixing, shock"]) / 7.27e-4, 1, 1)

    def test_laserfun_shift_is_the_one_predicted(self):
        """The excess on third-order dispersion is a pure shift towards early times, and its size is known."""
        field, exact = sc.solve("laserfun", "third order")
        case = sc.CASES["third order"]()
        step = 2 * np.pi / case.problem.window
        early = case.problem.beta3 * step**2 * case.problem.length / 6
        moved = np.fft.ifft(np.fft.fft(exact) * np.exp(1j * case.problem.omega * early))
        self.assertGreater(sc.deviation(field, exact), 100 * sc.deviation(field, moved))


class NumbersOfTheCourses(unittest.TestCase):
    """What a reader measures on the output of one ported solver."""

    def width(self, field, t):
        power = abs(field) ** 2
        mean = np.sum(t * power) / np.sum(power)
        return np.sqrt(np.sum((t - mean) ** 2 * power) / np.sum(power))

    def test_broadening(self):
        t = sc.axis(1024, 0.4)
        for case, factor in (("dispersion 2 L_D", 5**0.5), ("dispersion 4 L_D", 17**0.5), ("chirp +2", 0.2**0.5)):
            field, _ = sc.solve("pyofss", case)
            self.assertAlmostEqual(self.width(field, t) / (sc.T0 / 2**0.5), factor, 6)

    def test_any_shape_obeys_the_rms_law(self):
        """[J] 1.48 on the unequal pair of pulses."""
        case = sc.CASES["two pulses"]()
        t, spectrum = sc.axis(1024, 0.4), abs(np.fft.fft(case.problem.field)) ** 2
        rms_w = np.sqrt(np.sum(case.problem.omega**2 * spectrum) / np.sum(spectrum))
        wanted = cs.rms_after_dispersion(self.width(case.problem.field, t), rms_w, sc.BETA2, case.problem.length)
        self.assertAlmostEqual(self.width(sc.solve(sc.here("GMMNLSE", "laserfun")[0], "two pulses")[0], t) / wanted, 1, 8)

    def test_third_order_rms_law(self):
        """[P] p. 91."""
        t, sigma, z = sc.axis(2048, 0.1), 1 / 2**0.5, 5e4
        wanted = sigma * cs.rms_factor_third_order(sigma, 0, 1e-4, z)
        self.assertAlmostEqual(self.width(sc.solve("gnlse-python", "third order")[0], t) / wanted, 1, 5)

    def test_spm_spectrum(self):
        """Course spectrum series, its rms law and its four peaks at 3.5 pi."""
        t = sc.axis(1024, 0.1)
        field, _ = sc.solve("laserfun", "self-phase modulation")
        w = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(1024, 0.1))
        found = abs(np.fft.fftshift(np.fft.fft(field))) * 0.1
        wanted = abs(cs.spm_spectrum(w, sc.T0, 3.5 * np.pi))
        self.assertLess(np.max(abs(found - wanted)) / np.max(wanted), 1e-6)
        rms = np.sqrt(np.sum(w**2 * found**2) / np.sum(found**2)) * sc.T0 * 2**0.5
        self.assertAlmostEqual(rms / cs.rms_spectral_factor_spm(3.5 * np.pi), 1, 6)
        inner = found[1:-1]
        peaks = np.sum((inner > found[:-2]) & (inner > found[2:]) & (inner > 0.05 * found.max()))
        self.assertEqual(peaks, 4)
        self.assertEqual(t.size, 1024)

    def test_second_order_soliton_peak(self):
        """Four times the input peak power at half the period."""
        field, _ = sc.solve("gnlse-python", "soliton 2")
        start = sc.CASES["soliton 2"]().problem.field
        self.assertAlmostEqual(np.max(abs(field)) ** 2 / np.max(abs(start)) ** 2, 4, 5)

    def test_captions_of_figures_3_6_and_3_9(self):
        """[C] 0.5 W over 8 km: the captions exchange D = +17 and D = -17.

        Drawn as "anomalous" (fig. 3.9): peak near 0.3 W and a taller spectrum; as "normal" (fig. 3.6): the reverse.
        """
        t = sc.axis(1024, 0.4)
        start = cs.gaussian(t, sc.T0, 0.5)
        for beta2, peak, spectrum in ((sc.BETA2, 0.284, 1.80), (-sc.BETA2, 0.067, 0.62)):
            field = sc.SOLVERS["gnlse-python"](sc.problem("caption", t, start, 8e3, beta2=beta2, gamma=sc.GAMMA), 1e-10)[0]
            self.assertAlmostEqual(np.max(abs(field) ** 2), peak, 2)
            self.assertAlmostEqual(np.max(abs(np.fft.fft(field))) ** 2 / np.max(abs(np.fft.fft(start))) ** 2, spectrum, 1)

    def test_cross_phase_is_twice_self_phase(self):
        field, _ = sc.solve("pyofss", "cross-phase modulation")
        case = sc.CASES["cross-phase modulation"]()
        start = np.conj(case.problem.field)
        linear = np.exp(-0.5j * sc.BETA2 * np.pi**2 * 1e3)  # W = pi rad/ps
        weak = np.angle(sc.line(field, 50) / sc.line(start, 50) / linear)
        pump = np.angle(sc.line(field, 0) / sc.line(start, 0))
        self.assertAlmostEqual(pump, -1.2, 6)
        # The idler it feeds adds gamma P / (|beta2| W^2) = 0.0056 to the factor two.
        self.assertAlmostEqual(weak / pump, 2 + sc.GAMMA / (abs(sc.BETA2) * np.pi**2), 3)

    def test_idler_of_figure_3_22(self):
        """-32.6 dBm for 0 dBm of pump and -3 dBm of signal."""
        field, _ = sc.solve(sc.here("GMMNLSE", "laserfun")[0], "four-wave mixing")
        ratio = abs(sc.line(field, -2)) ** 2 / (sc.SEED**2 * 1e-3)
        self.assertAlmostEqual(-3 + 10 * np.log10(ratio), -32.6, 1)


class WrongPhysicsIsRefused(unittest.TestCase):
    """The same comparison with one false parameter in the formula must fail."""

    def test_one_per_cent_or_one_sign(self):
        t = sc.axis(1024, 0.4)
        s = sc.axis(1024, 0.1)
        u = sc.axis(1024, 0.2)
        z = 4 * sc.L_D
        phase = 3.5 * np.pi
        wrong = {
            "beta2 off by 1 %": ("dispersion 4 L_D", cs.gaussian_dispersed(t, sc.T0, 1e-3, 1.01 * sc.BETA2, z)),
            "sign of beta2": ("dispersion 4 L_D", cs.gaussian_dispersed(t, sc.T0, 1e-3, -sc.BETA2, z)),
            "sign of the chirp": ("chirp +2", cs.gaussian_dispersed(t, sc.T0, 1e-3, sc.BETA2, 0.4 * sc.L_D, -2)),
            "gamma off by 1 %": ("self-phase modulation", cs.self_phase_modulation(cs.gaussian(s, sc.T0, 1.0), 1.01 * phase, 1)),
            "sign of the phase": ("self-phase modulation", cs.self_phase_modulation(cs.gaussian(s, sc.T0, 1.0), -phase, 1)),
            "soliton phase as printed": ("soliton 1", np.conj(cs.soliton(u, sc.T0, sc.BETA2, sc.GAMMA, np.pi / 4 * sc.L_D))),
        }
        for name, (case, false) in wrong.items():
            for solver in sc.WITHOUT_SHOCK:
                with self.subTest(wrong=name, solver=solver):
                    self.assertGreater(sc.deviation(sc.solve(solver, case)[0], false), 1e-2)

    def refused(self, case, function, falsify, solvers):
        """The exact solution of ``case`` rebuilt with one false argument, against the true outputs."""
        true = getattr(cs, function)
        build = {"third order": sc.third_order, "soliton 2": lambda: sc.soliton(1, 2), "four-wave mixing": sc.four_wave_mixing,
                 "four-wave mixing, shock": lambda: sc.four_wave_mixing(1, True), "cross-phase modulation": sc.cross_phase}[case]
        with mock.patch.object(cs, function, lambda *a, **k: falsify(true, *a, **k)):
            false = build().exact
        measure = (lambda f, e: sc.line_deviation(f, e, sc.WEAK_LINES[case])) if case in sc.WEAK_LINES else sc.deviation
        for solver in solvers:
            with self.subTest(case=case, solver=solver):
                field, exact = sc.solve(solver, case)
                self.assertGreater(measure(field, false), 3 * measure(field, exact))
                self.assertGreater(measure(field, false), 2 * EXCEPTIONS.get((solver, case), (LIMITS[case],))[0])

    def test_one_per_cent_on_the_other_cases(self):
        third = lambda f, t, t0, p, beta3, z: f(t, t0, p, 1.01 * beta3, z)
        order_two = lambda f, t, t0, b, g, z, n=1: f(t, t0, b, g, 1.01 * z, n)
        pump = lambda f, w, z, p, g, b, **k: f(w, z, 1.01 * p, g, b, **k)
        no_shock = lambda f, w, z, p, g, b, **k: f(w, z, p, g, b, **{**k, "carrier": np.inf})
        self.refused("third order", "gaussian_third_order", third, sc.here("gnlse-python", "pyofss", "GMMNLSE"))
        self.refused("soliton 2", "soliton", order_two, sc.WITHOUT_SHOCK)
        self.refused("cross-phase modulation", "weak_sidebands", pump, sc.WITHOUT_SHOCK)
        self.refused("four-wave mixing", "weak_sidebands", pump, sc.WITHOUT_SHOCK)
        self.refused("four-wave mixing, shock", "weak_sidebands", no_shock, sc.here("laserfun", "GMMNLSE", "pyofss", "gnlse-python"))

    def test_power_loss_taken_as_field_loss(self):
        field, exact = sc.solve("laserfun", "loss")
        self.assertGreater(sc.deviation(field, exact * np.exp(-cs.loss_per_metre(0.2) * 50e3)), 1)


if __name__ == "__main__":
    unittest.main()
