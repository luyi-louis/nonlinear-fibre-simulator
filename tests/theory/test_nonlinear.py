"""Dispersion and Kerr effect together: proofs of the formulas, then the ported solvers."""

import functools
import unittest

import mpmath as mp
import numpy as np

from tests.comparisons import propagation_adapters as adapters
from tests.theory import course_solutions as cs
from tests.theory import nonlinear_solutions as nl
from tests.theory import solver_cases as sc
from tests.theory.test_solutions import misfit

FOUR = sc.WITHOUT_SHOCK
B2, G = mp.mpf("-0.8"), mp.mpf("0.7")

# [O] p. 78: 70 dB amplifier.  1.9 W, 500 m, 11.4 /W/km, pump 6.8 nm above the dispersion zero, slope 0.03.
PUMP, LENGTH, GAMMA, WAVELENGTH = 1.9, 500.0, 11.4e-3, 1566.5e-9
D = 0.03 * (1566.5 - 1559.7) * 1e-6  # s/m^2
BETA2 = cs.beta2_from_d(D, WAVELENGTH) * 1e24  # ps^2/m
WINDOW, BINS = 20.0, tuple(range(5, 74, 4))  # 0.25 to 3.65 THz; odd lines, so that their products in pairs fall between them
BOTH_SIDES = BINS + tuple(-k for k in BINS)


class Formulas(unittest.TestCase):
    def test_breather(self):
        for offset in ("0.9", "1.7"):
            field = lambda t, z: nl.breather(t, z, mp.mpf(2), B2, G, mp.mpf(offset))
            self.assertLess(misfit(field, beta2=B2, gamma=G), 1e-20)
            self.assertAlmostEqual(abs(field(mp.mpf(0), mp.mpf(0))) ** 2 / nl.breather_peak(2, -0.8, 0.7, float(offset)), 1, 14)
            self.assertLess(abs(abs(field(mp.mpf("0.4"), mp.mpf(60))) ** 2 - 2), 1e-15)

    def test_standing_waves(self):
        for name, beta2 in (("dn", B2), ("cn", B2), ("sn", -B2)):
            field = lambda t, z: nl.standing_wave(name, t, z, mp.mpf("1.3"), beta2, G, mp.mpf("0.6"))
            self.assertLess(misfit(field, beta2=beta2, gamma=G), 1e-20)
            self.assertGreater(misfit(field, beta2=-beta2, gamma=G), 1e-2)

    def test_moving_soliton(self):
        still = lambda t, z: cs.soliton(t, mp.mpf("1.3"), B2, G, z)
        self.assertLess(misfit(lambda t, z: nl.moving(still, t, z, mp.mpf("0.9"), B2), beta2=B2, gamma=G), 1e-20)

    def test_parametric_gain_is_the_two_by_two_matrix(self):
        for offset in (2.0, 9.0, nl.matched_offset(PUMP, GAMMA, BETA2), 18.5):
            up, down = cs.weak_sidebands(offset, LENGTH, PUMP, GAMMA, BETA2)[:, 0]
            signal, idler = nl.parametric_gain(LENGTH, PUMP, GAMMA, BETA2 * offset**2)
            self.assertAlmostEqual(abs(up) ** 2 / signal, 1, 9)
            self.assertAlmostEqual(abs(down) ** 2 / idler, 1, 9)

    def test_phase_sensitive_extremes(self):
        matrix = cs.weak_sidebands(nl.matched_offset(1, 1, -1), 0.8, 1, 1, -1)
        turns = np.exp(1j * np.linspace(0, 2 * np.pi, 20001))
        gains = abs(matrix[0, 0] + matrix[0, 1] * turns) ** 2
        for found, wanted in zip((gains.max(), gains.min()), nl.phase_sensitive_extremes(np.cosh(0.8) ** 2)):
            self.assertAlmostEqual(found / wanted, 1, 6)
        self.assertAlmostEqual(np.prod(nl.phase_sensitive_extremes(7.3)), 1, 12)

    def test_calculator(self):
        """[O] p. 78: peak near 1582 nm on the measured curve; 88 dB without loss for 70 dB measured."""
        peak = nl.matched_offset(PUMP, GAMMA, BETA2)  # rad/ps
        self.assertAlmostEqual(BETA2 * 1e3, -0.2657, 3)  # ps^2/km
        self.assertAlmostEqual(peak / 2 / np.pi, 2.03, 2)  # THz
        wavelength = 1 / (1 / WAVELENGTH - peak * 1e12 / 2 / np.pi / cs.LIGHT)
        self.assertAlmostEqual(wavelength * 1e9, 1583.3, 1)
        self.assertAlmostEqual(10 * np.log10(nl.parametric_gain(LENGTH, PUMP, GAMMA, BETA2 * peak**2)[0]), 88.05, 1)
        self.assertAlmostEqual(nl.breather_peak(1, -1, 1, np.sqrt(2)), (1 + np.sqrt(2)) ** 2, 12)  # 5.83 times


# ------------------------------------------------------------------ the ported solvers
@functools.lru_cache(maxsize=None)
def amplifier(shock=False):
    """Weak waves launched on one side, 160 dB under the pump: 88 dB of gain leaves them 72 dB under it."""
    return sc.seeded("fopa", 1024, WINDOW, PUMP, LENGTH, BINS, False, sc.SIX if shock else FOUR,
                     beta2=BETA2, gamma=GAMMA, shock=shock, seed=1e-8)


def solved(solver, case, tolerance=1e-12):
    if solver == "Cornell":  # its photon noise, amplified by 88 dB, would drown waves this weak
        return np.conj(adapters.run_cornell(case.problem, tolerance, quiet=1e20)[0])
    return np.conj(sc.SOLVERS[solver](case.problem, tolerance)[0])


def periodic(name, modulus=0.8, periods=4, points=256):
    """0.5 km of a 10 ps wave over one soliton period; the grid holds whole periods."""
    beta2 = -sc.BETA2 if name == "sn" else sc.BETA2
    window = periods * nl.standing_period(name, sc.T0, modulus)
    t, z = sc.axis(points, window / points), np.pi / 2 * sc.L_D
    wave = lambda s: nl.standing_wave(name, t, s, sc.T0, beta2, sc.GAMMA, modulus)
    return sc.Case(sc.problem(name, t, wave(0), z, beta2=beta2, gamma=sc.GAMMA), wave(z), FOUR)


def growing_breather(points=256, start=-4.0, stop=0.0):
    """1 W of nearly constant wave; the 1 % ripple grows to 5.8 times the mean, [D]."""
    offset = nl.matched_offset(1.0, sc.GAMMA, sc.BETA2)
    window = 4 * 2 * np.pi / offset
    t = sc.axis(points, window / points)
    wave = lambda x: nl.breather(t, x / sc.GAMMA, 1.0, sc.BETA2, sc.GAMMA, offset)
    return sc.Case(sc.problem("breather", t, wave(start), (stop - start) / sc.GAMMA, beta2=sc.BETA2, gamma=sc.GAMMA), wave(stop), FOUR)


def crowd(seed=3, points=512, window=200.0):
    """Eight random pulses that overlap, chirped and off centre: no symmetry left to help a solver."""
    draw, t = np.random.default_rng(seed), sc.axis(points, window / points)
    field = 0j
    for place in np.linspace(-60, 60, 8):
        size, chirp, offset, turn = draw.random(4)
        field = field + cs.gaussian(t - place, sc.T0, 0.2 + size, 2 * chirp - 1) * np.exp(1j * (offset - 0.5) * 0.4 * t + 2j * np.pi * turn)
    return t, field


class Solvers(unittest.TestCase):
    def assert_close(self, build, limits):
        case = build()
        for solver in case.solvers:
            with self.subTest(solver=solver):
                found = sc.deviation(solved(solver, case), case.exact)
                self.assertLess(found, limits.get(solver, limits["all"]))

    def test_waves_that_never_change(self):
        for name in ("dn", "cn", "sn"):
            self.assert_close(lambda: periodic(name), {"all": 1e-9, "GMMNLSE": 1e-6})

    def test_breather(self):
        self.assert_close(growing_breather, {"all": 1e-6, "GMMNLSE": 1e-4})  # GMMNLSE splits its steps, second order

    def test_amplifier_of_70_db(self):
        """Every line of the gain curve, signals and idlers, from 0 to 88 dB."""
        for shock in (False, True):
            case = amplifier(shock)
            for solver in sc.SHOCK_ONLY if shock else FOUR:
                with self.subTest(solver=solver):
                    field = solved(solver, case, 1e-13)
                    self.assertLess(sc.line_deviation(field, case.exact, BOTH_SIDES), 2e-4)
                    for k in BOTH_SIDES:
                        self.assertAlmostEqual(20 * np.log10(abs(sc.line(field, k) / sc.line(case.exact, k))), 0, delta=0.02)

    def test_phase_sensitive_gain(self):
        """Signal and idler together, sixteen relative phases: between +14 dB and -14 dB."""
        window, pump, z = 40.0, 1.0, 0.8 / sc.GAMMA
        offset = 2 * np.pi * 4 / window
        beta2 = -2 * sc.GAMMA * pump / offset**2
        matrix, t = cs.weak_sidebands(offset, z, pump, sc.GAMMA, beta2), sc.axis(64, window / 64)
        limits = nl.phase_sensitive_extremes(np.cosh(0.8) ** 2)
        for solver in FOUR:
            gains = []
            for turn in np.exp(2j * np.pi * np.arange(16) / 16):
                start = 1 + 1e-5 * (np.exp(1j * offset * t) + np.conj(turn) * np.exp(-1j * offset * t))
                case = sc.Case(sc.problem("psa", t, start, z, beta2=beta2, gamma=sc.GAMMA), None, FOUR)
                found = abs(sc.line(solved(solver, case, 1e-13), 4)) ** 2 / 1e-10
                self.assertAlmostEqual(found, abs(matrix[0, 0] + matrix[0, 1] * turn) ** 2, 3)
                gains.append(found)
            self.assertGreater(max(gains), 0.96 * limits[0])
            self.assertLess(max(gains), limits[0] * 1.001)
            self.assertGreater(min(gains), limits[1] * 0.999)

    def test_moving_soliton(self):
        """Carrier 100 GHz higher: 17.8 ps of delay over 1.3 km and nothing else."""
        t, offset, z = sc.axis(1024, 0.3), 0.2 * np.pi, np.pi / 4 * sc.L_D
        still = lambda s, x: cs.soliton(s, sc.T0, sc.BETA2, sc.GAMMA, x)
        wave = lambda x: nl.moving(still, t, x, offset, sc.BETA2)
        self.assert_close(lambda: sc.Case(sc.problem("moving", t, wave(0), z, beta2=sc.BETA2, gamma=sc.GAMMA), wave(z), FOUR), {"all": 1e-6})

    def test_mid_span_conjugation(self):
        """[O] p. 108: fibre, conjugation, same fibre: any field comes back conjugated.  Not with loss."""
        t, start = crowd()
        z = 0.5 * sc.L_D
        for solver in FOUR:
            for loss in (0.0, 2e-4):
                build = lambda field: sc.Case(sc.problem("opc", t, field, z, beta2=sc.BETA2, gamma=sc.GAMMA, loss_db_per_m=loss), None, FOUR)
                back = solved(solver, build(np.conj(solved(solver, build(start))) * 10 ** (loss * z / 20)))
                found = sc.deviation(back * 10 ** (loss * z / 20), np.conj(start))
                with self.subTest(solver=solver, loss=loss):
                    (self.assertGreater if loss else self.assertLess)(found, 1e-3 if loss else 1e-8)

    def test_conserved_quantities(self):
        """Energy, momentum and Hamiltonian of a random crowd of pulses."""
        t, start = crowd()
        before = nl.invariants(start, t[1] - t[0], sc.BETA2, sc.GAMMA)
        for solver in FOUR:
            case = sc.Case(sc.problem("crowd", t, start, sc.L_D, beta2=sc.BETA2, gamma=sc.GAMMA), None, FOUR)
            end = solved(solver, case)
            after = nl.invariants(end, t[1] - t[0], sc.BETA2, sc.GAMMA)
            with self.subTest(solver=solver):
                np.testing.assert_allclose(after, before, rtol=1e-5 if solver == "GMMNLSE" else 1e-9)
                wrong = [nl.invariants(a, t[1] - t[0], -sc.BETA2, sc.GAMMA)[2] for a in (start, end)]
                self.assertGreater(abs(wrong[1] / wrong[0] - 1), 0.05)


class WrongPhysicsIsRefused(unittest.TestCase):
    def test_sign_and_one_per_cent(self):
        for name in ("dn", "cn", "sn"):
            case = periodic(name)
            for factor in (0.99, -1):
                false = sc.Case(sc.problem(name, sc.axis(256, case.problem.dt), np.conj(case.problem.field), case.problem.length,
                                           beta2=case.problem.beta2 * factor, gamma=sc.GAMMA), case.exact, FOUR)
                self.assertGreater(sc.deviation(solved("pyofss", false), case.exact), 1e-3)

    def test_amplifier(self):
        case = amplifier()
        false = sc.seeded("fopa", 1024, WINDOW, PUMP, LENGTH, BINS, False, FOUR, beta2=BETA2, gamma=0.99 * GAMMA, seed=1e-8)
        self.assertGreater(sc.line_deviation(false.exact, case.exact, BINS), 0.05)


if __name__ == "__main__":
    unittest.main()
