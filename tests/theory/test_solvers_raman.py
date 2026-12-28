"""Six solvers against the exact solutions of the Raman effect.

Every solver samples the delayed response h(t) on the time grid and replaces its
integral by a sum: up to 2 % on the gain at 4 fs.  The same formulas, fed with
that sum instead of the integral, leave the true errors alone; the way each
code samples h was read in its source and nothing is fitted.  A deviation that
survives does not come from the sampling.
"""

import unittest
from unittest import mock

import numpy as np

from tests.theory import course_solutions as cs
from tests.theory import solver_cases as sc

SOUND = sc.here("laserfun", "GMMNLSE", "pyofss, Raman factor undone")
GAIN = {  # (solver, case): limit with the sampled response, reason above 1e-4
    ("laserfun", "Raman gain"): (1e-4, ""),
    ("gnlse-python", "Raman gain"): (1e-4, ""),
    ("pyofss, Raman factor undone", "Raman gain"): (1e-4, ""),
    ("GMMNLSE", "Raman gain"): (1e-3, "second-order splitting, 1500 steps"),
    ("pyofss, Raman factor undone", "Raman gain, shock"): (1e-4, ""),
    ("GMMNLSE", "Raman gain, shock"): (1e-3, "second-order splitting, 1500 steps"),
    ("laserfun", "Raman gain, shock"): (5e-3, "its self-steepening grid is off by up to one line"),
    ("pyLaserPulse, Raman factor undone", "Raman gain, shock"): (1e-4, ""),
    ("Cornell", "Raman gain, two-part silica"): (1e-4, ""),
}
GAIN = {pair: limit for pair, limit in GAIN.items() if sc.here(pair[0])}


class RamanWithoutDispersion(unittest.TestCase):
    """A 100 fs pulse, 5 rad of Kerr phase: only the phase of the field moves."""

    def test_nothing_remains_with_the_sampled_response(self):
        for solver in SOUND + ("gnlse-python",):
            with self.subTest(solver=solver):
                self.assertLess(sc.verdict_as_sampled(solver, "Raman pulse"), 1e-8)

    def test_size_and_order_of_the_deviation_from_the_integral(self):
        """dt^2 (1/tau1^2 + 1/tau2^2)/12 of the Raman phase, four times less with half the step."""
        predicted = 0.18 * 5 * 0.004**2 * (1 / sc.SILICA[0] ** 2 + 1 / sc.SILICA[1] ** 2) / 12
        for solver in SOUND:
            with self.subTest(solver=solver):
                coarse, fine = (sc.verdict(solver, "Raman pulse", f) for f in (1, 2))
                self.assertAlmostEqual(coarse / predicted, 1, 1)
                self.assertAlmostEqual(coarse / fine, 4, 1)

    def test_power_is_frozen(self):
        for solver in SOUND + ("gnlse-python",):
            field, exact = sc.solve(solver, "Raman pulse")
            self.assertLess(np.max(abs(abs(field) ** 2 - abs(exact) ** 2)) / 1000, 1e-5)

    def test_gnlse_reads_the_response_half_a_step_early(self):
        """First order: twice better, not four times, with half the step."""
        coarse, fine = (sc.verdict("gnlse-python", "Raman pulse", f) for f in (1, 2))
        self.assertGreater(fine, 3 * sc.verdict("laserfun", "Raman pulse", 2))
        self.assertLess(coarse / fine, 2.6)

    def test_pyofss_factor_does_not_depend_on_the_step(self):
        coarse, fine = (sc.verdict("pyofss", "Raman pulse", f) for f in (1, 2))
        self.assertGreater(fine, 0.5)
        self.assertAlmostEqual(coarse / fine, 1, 1)


class RamanGainOfWeakWaves(unittest.TestCase):
    """100 W, 40 m: 40 weak waves from -23 to +23 THz in one run."""

    def test_nothing_remains_with_the_sampled_response(self):
        for (solver, case), (limit, _) in GAIN.items():
            with self.subTest(solver=solver, case=case):
                self.assertLess(sc.verdict_as_sampled(solver, case), limit)

    def test_one_per_cent_on_the_response_is_refused(self):
        true = cs.weak_sidebands
        for solver, case in GAIN:
            right = sc.verdict_as_sampled(solver, case)
            with mock.patch.object(cs, "weak_sidebands", lambda *a, raman=0, **k: true(*a, raman=1.01 * raman, **k)):
                wrong = sc.verdict_as_sampled(solver, case)
            with self.subTest(solver=solver, case=case):
                self.assertGreater(wrong, 3 * right)
                self.assertGreater(wrong, 2 * GAIN[solver, case][0])

    def test_gain_at_13_terahertz(self):
        """About 11 dB of gain on the red side, as much loss on the blue side."""
        case = sc.CASES["Raman gain"]()
        field, _ = sc.solve("laserfun", "Raman gain", 2)
        start = np.conj(case.problem.field)
        for k, sign in ((-108, 1), (108, -1)):
            gain = 10 * np.log10(abs(sc.line(field, k) / sc.line(start, k)) ** 2)
            response = sc.silica_response(2 * np.pi * k / 8.192, "blow-wood")
            rule = 10 * np.log10(np.e) * 40 * cs.raman_gain(100, sc.GAMMA, 0.18, response)
            self.assertAlmostEqual(rule, sign * 10.87, 1)
            self.assertLess(abs(gain - rule), 1)  # the rule ignores the opposite wave, the matrix does not

    def test_cornell_is_first_order_in_the_time_step(self):
        """Its slower part starts at 2/tau, so the sum adds dt/tau.

        At 4 fs the second-order error of the fast part cancels most of it, by chance: the gain is
        then right to 1.6e-3, against 5.2e-3 at 2 fs.
        """
        coarse, fine = (sc.verdict("Cornell", "Raman gain, two-part silica", f) for f in (1, 2))
        self.assertGreater(fine, 2 * coarse)
        self.assertLess(sc.verdict_as_sampled("Cornell", "Raman gain, two-part silica", 2), 1e-4)

    def test_defects_of_the_originals_show(self):
        self.assertGreater(sc.verdict_as_sampled("pyofss", "Raman gain"), 0.5)
        self.assertGreater(sc.verdict_as_sampled("pyLaserPulse", "Raman gain, shock"), 2)


if __name__ == "__main__":
    unittest.main()
