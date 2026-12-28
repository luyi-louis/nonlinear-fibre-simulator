"""Rare-earth amplifiers: the formulas against their equations, then the ports against the formulas.

Both ports advance gain and pump by one Euler step, P + g P dz: their error is
proportional to the step.  A run and a second one with half the step give the
limit, 2 x fine - coarse, whose own error is of the order of (g dz)^2, 1e-4 here.
Each comparison also refuses a wrong physics.
Known differences with the originals are pinned at the value the theory gives them.
"""

import math
from pathlib import Path
import tempfile
import unittest

import mpmath as mp
import numpy as np
from scipy.integrate import dblquad, solve_ivp
from scipy.special import erf

from fibre_simulator.compat.cornell import gain_medium
from fibre_simulator.compat.cornell.erbium_population import FJ_Er
from fibre_simulator.compat.cornell.gain_rate_solver import solve_gain_rate_eqn_helpers
from fibre_simulator.compat.cornell.propagation_defaults import load_default_GMMNLSE_propagate
from tests.theory import erbium_solutions as es
from tests.theory import run_erbium as run

C, ALPHA, GAIN, PUMP_SAT = es.COURSE, run.ALPHA, run.GAIN, run.PUMP_SAT
SIGNAL_SAT = es.signal_saturation(C["signal_wavelength"], C["area"], C["lifetime"], C["signal_section"])


def integrate(rates, start, length, **options):
    return solve_ivp(rates, (0, length), start, method="DOP853", rtol=1e-12, atol=1e-20, **options)


def decibels(ratio):
    return 10 * np.log10(ratio)


class FormulasAgainstTheirEquations(unittest.TestCase):
    def test_pump_alone(self):
        """[C] 2.36 cancelled to 25 digits by the Lambert function; the port of it used here agrees to 1e-13."""
        mp.mp.dps = 40
        for ratio in (0.1, 1, 50, 100):
            exact = lambda z: mp.lambertw(ratio * mp.exp(ratio - 2 * z)).real
            for z in (mp.mpf("0.3"), mp.mpf(4), mp.mpf(10)):
                x = exact(z)
                self.assertLess(abs(mp.diff(exact, z) * (1 + x) / (-2 * x) - 1), 1e-25)
                self.assertLess(abs(es.pump_alone(float(z), ratio * 1e-3, 1e-3, 2.0) / (1e-3 * float(x)) - 1), 1e-13)
        self.assertTrue(np.isfinite(es.pump_alone(1.0, 5.0, 1e-3, 2.0)))  # 5000 times saturation: no overflow

    def test_two_limits_of_the_course(self):
        self.assertLess(abs(es.pump_alone(3.0, 1e-9, 1e-3, 2.0) / (1e-9 * math.exp(-6)) - 1), 2e-6)  # 2.38
        self.assertLess(abs(es.pump_alone(3.0, 1.0, 1e-3, 2.0) / (1.0 - 2.0 * 1e-3 * 3.0) - 1), 1e-5)  # 2.40

    def test_any_waves_against_the_rate_equations(self):
        """[P] p. 11 and 12: two pumps and two signals of unrelated sections; then [C] 2.34 and 2.35."""
        power, scale = np.array([60e-3, 20e-3, 1e-3, 1e-5]), np.array([2.0, 1.3, 1.3, 1.25]) * 1e-3
        absorbed, emitted = np.array([2.0, 0.9, 1.1, 0.4]), np.array([0.0, 0.3, 1.3, 0.8])

        def rates(z, p):
            up, both = np.sum(absorbed * p / scale), np.sum((absorbed + emitted) * p / scale)
            excited = up / (both + 1)
            return ((absorbed + emitted) * excited - absorbed) * p

        for length in (0.5, 6.0, 20.0):
            found = es.two_level_output(power, scale, absorbed, emitted, length)[0]
            np.testing.assert_allclose(found, integrate(rates, power, length).y[:, -1], rtol=1e-9)

        def course(z, p):
            x, s = p[0] / PUMP_SAT, p[1] / SIGNAL_SAT
            return [-ALPHA * (1 + s / 2) / (1 + x + s) * p[0], GAIN * (x - 1) / (1 + x + s) * p[1]]

        for start in ((50e-3, 1e-6), (20e-3, 5e-3), (1e-3, 1e-3)):
            np.testing.assert_allclose(run.exact(*start, 10.0), integrate(course, start, 10.0).y[:, -1], rtol=1e-9)

    def test_populations(self):
        """[C] 2.24 to 2.26 at rest: 2.30 and 2.31 when level 3 empties at once."""
        for pump, signal in ((400.0, 0.0), (400.0, 900.0), (5e3, 30.0)):
            upper = 1e-12
            n = es.three_level_fractions(pump, signal, upper, 10e-3)
            self.assertAlmostEqual((signal * (n[0] - n[1]) + n[2] / upper) / (n[1] / 10e-3), 1, 9)
            self.assertAlmostEqual(es.excited_fraction(pump * 10e-3, 2 * signal * 10e-3), n[1], 8)

    def test_weak_signal(self):
        """Gain, transparency, best length and pump needed are four readings of the same solution."""
        length, pump = 8.0, 30e-3
        left, right = es.two_level_output([pump, 1e-15], run.SCALE, [ALPHA, GAIN], [0, GAIN], length)[0]
        found = es.weak_signal_log_gain(length, pump, es.pump_alone(length, pump, PUMP_SAT, ALPHA), PUMP_SAT, ALPHA, GAIN)
        self.assertAlmostEqual(found, math.log(right / 1e-15), 7)
        self.assertAlmostEqual(es.pump_for_gain(found, length, run.SCALE[0], ALPHA, 0, GAIN, GAIN) / pump, 1, 9)
        self.assertAlmostEqual(es.transparency_pump(run.SCALE[0], ALPHA, 0, GAIN, GAIN) / PUMP_SAT, 1, 12)
        best = es.best_length(pump, PUMP_SAT, ALPHA)
        gains = [es.weak_signal_log_gain(z, pump, es.pump_alone(z, pump, PUMP_SAT, ALPHA), PUMP_SAT, ALPHA, GAIN) for z in (best - 0.05, best, best + 0.05)]
        self.assertEqual(np.argmax(gains), 1)
        self.assertLess(abs(es.weak_signal_log_gain_course(3.0, 0.1, PUMP_SAT, ALPHA, GAIN) / es.weak_signal_log_gain(3.0, 0.1, es.pump_alone(3.0, 0.1, PUMP_SAT, ALPHA), PUMP_SAT, ALPHA, GAIN) - 1), 1e-4)

    def test_saturated_gain(self):
        start, gains = np.array([0.02, 0.05, 0.01]), np.array([2.0, 1.1, 0.0])
        done = integrate(lambda z, e: gains * e / (1 + e.sum()), start, 5.0).y[:, -1]
        np.testing.assert_allclose(es.saturated_spectrum(start, gains, 1.0, 5.0), done, rtol=1e-10)
        self.assertAlmostEqual(es.saturated_energy(5.0, 0.08, 1.0, 2.0), es.saturated_spectrum([0.08], [2.0], 1.0, 5.0)[0], 12)
        entered = np.array([0.02, 0.1, 0.3])  # [F]: energy ahead of three instants, unit saturation
        out = integrate(lambda z, u: 2.0 * -np.expm1(-u), entered, 1.0, dense_output=True)
        slope = (integrate(lambda z, u: 2.0 * -np.expm1(-u), entered + 1e-6, 1.0).y[:, -1] - out.y[:, -1]) / 1e-6
        np.testing.assert_allclose(es.gain_along_the_pulse(entered, 1.0, math.exp(2.0)), slope, rtol=1e-5)

    def test_spontaneous_emission_and_overlap(self):
        for excited in (0.3, 0.5, 0.75, 1.0):  # absorbing, transparent, amplifying, all excited
            net = 1.3 * excited - 1.1 * (1 - excited)
            done = integrate(lambda z, n: net * n + 1.3 * excited, [0.0], 4.0).y[0, -1]
            self.assertAlmostEqual(es.spontaneous_photons(excited, 1.1, 1.3, 4.0) / done, 1, 9)
        surface = dblquad(lambda r, _: 2 / np.pi / 1.4**2 * math.exp(-2 * r**2 / 1.4**2) * r, 0, 2 * np.pi, 0, 1.0)[0]
        self.assertAlmostEqual(es.gaussian_overlap(1.0, 1.4), surface, 10)


class NumbersToCheckWithAPocketCalculator(unittest.TestCase):
    """Values printed or drawn in [C]; a drawing is read to about one division in twenty."""

    def test_table_2_2(self):
        self.assertAlmostEqual(ALPHA, 2.0, 12)
        self.assertAlmostEqual(GAIN, 1.2, 12)
        self.assertAlmostEqual(es.decibels(ALPHA), 8.7, 1)
        self.assertAlmostEqual(es.decibels(GAIN), 5.2, 1)
        self.assertAlmostEqual(PUMP_SAT * 1e3, 1.0, 1)
        self.assertAlmostEqual(SIGNAL_SAT * 1e3, 0.5, 1)

    def test_figures(self):
        self.assertLess(abs(es.pump_alone(10.0, 50e-3, PUMP_SAT, ALPHA) / 50e-3 - 0.61), 0.01)  # fig. 2.5
        self.assertLess(abs(es.pump_alone(10.0, 20e-3, PUMP_SAT, ALPHA) / 20e-3 - 0.11), 0.01)
        pump, signal = run.exact(50e-3, 1e-6, 10.0)  # fig. 2.6
        self.assertLess(abs(pump * 1e3 - 7), 0.5)
        self.assertLess(abs(signal * 1e3 - 15.5), 0.5)
        self.assertLess(abs(decibels(run.exact(20e-3, 1e-6, 10.0)[1] / 1e-6) - 33), 1)  # fig. 2.8
        self.assertLess(abs(es.best_length(5e-3, PUMP_SAT, ALPHA) - 2.8), 0.1)
        self.assertLess(abs(decibels(run.exact(20e-3, 1e-8, 10.0)[1] / 1e-8) - 40), 1)  # fig. 2.10
        self.assertAlmostEqual(es.quantum_limit(980, 1550), 0.632, 3)  # fig. 2.11

    def test_figure_2_11(self):
        """The axis reads Ps(L)/Pp(0); the curves are Ps(L)/(Pp(0) + Ps(0)), read at 5 and 10 mW of signal."""
        for pump, drawn in ((10e-3, (0.33, 0.497)), (20e-3, (0.433, 0.533)), (50e-3, (0.532, 0.577)), (200e-3, (0.60, 0.613))):
            for signal, read in zip((5e-3, 10e-3), drawn):
                out = run.exact(pump, signal, 10.0)[1]
                self.assertLess(abs(out / (pump + signal) - read), 0.004)
                self.assertGreater(abs(out / pump - read), 0.015)

    def test_axis_of_figure_2_9(self):
        """Printed in mW from 0 to 0.1: only 0 to 0.1 W gives the curves (10 dB for 2 m, 45 dB for 10 m)."""
        gain = lambda pump, length: decibels(run.exact(pump, 1e-6, length)[1] / 1e-6)
        self.assertLess(abs(gain(0.1, 2.0) - 10), 0.5)
        self.assertLess(abs(gain(0.1, 10.0) - 45), 1)
        self.assertLess(gain(0.1e-3, 2.0), -9)  # what 0.1 mW would give

    def test_noise_figure(self):
        self.assertAlmostEqual(decibels(es.noise_figure(1e4, 1.0)), 3.01, 2)  # [P] p. 46


class CornellAmplifier(unittest.TestCase):
    def test_populations_of_two_levels(self):
        """[C] 2.30 and 2.31, no propagation: exact but for the Planck constant of the source (2e-8)."""
        for pump, signal in ((0.2e-3, 0.0), (5e-3, 1e-3), (50e-3, 30e-3)):
            ions = run.cornell_ions(pump, 1, 1.0)
            ions["pump_direction"] = "co"
            photon = np.full((1, 1, 1, 1, 1), es.photon(C["signal_wavelength"]))
            found = solve_gain_rate_eqn_helpers()["solve_N"](
                {"scalar": 1.0}, ions, 0.0, ions["N_total"], photon, None, ions["overlap_factor"], ions["cross_sections_pump"],
                ions["cross_sections"], pump, 0.0, 0.0, 0.0, np.full((1,) * 6, signal, dtype=complex), False,
            ) / ions["N_total"]
            self.assertLess(abs(np.ravel(found)[0] / es.excited_fraction(pump / PUMP_SAT, signal / SIGNAL_SAT) - 1), 3e-8)
            self.assertGreater(abs(np.ravel(found)[0] / es.excited_fraction(1.01 * pump / PUMP_SAT, signal / SIGNAL_SAT) - 1), 1e-4)

    def test_nine_erbium_levels(self):
        """[C] 2.24 to 2.26: Cornell's erbium equations with only the first three levels at work.

        Its model never empties level 3 by the pump; the formula drops that term too.
        """
        rates = np.zeros((9, 9))
        rates[1, 0] = 1 / C["lifetime"]
        solve, um2 = solve_gain_rate_eqn_helpers()["solve_N"], 1e12
        pumped, amplified = np.zeros(15), np.zeros(15)
        pumped[6] = C["pump_section"] * um2  # ground to 4I11/2
        amplified[[7, 12]] = C["signal_section"] * um2  # ground to 4I13/2 and back
        for upper in (1e-3, 1e-5):
            equations = {"ss": FJ_Er(), "Arad": rates, "Gammai": np.full(8, 1 / upper) * (np.arange(8) > 0), "kijkl": np.zeros((1, 4))}
            ions = {"pump_wavelength": 980.0, "pump_direction": "co", "include_ASE": False, "energy_levels": [""] * 9, "N": {"eqn": equations}}
            for pump, signal in ((1e-3, 0.0), (5e-3, 2e-3), (50e-3, 1e-3)):
                found = np.ravel(solve(
                    {"scalar": 1.0}, ions, np.zeros((1,) * 7 + (8,)), 2e6, np.full((1,) * 5, es.photon(C["signal_wavelength"])), None,
                    {"pump": 1 / 50, "signal": 1 / 50}, run._axis(pumped), run._axis(amplified), pump, 0.0, 0.0, 0.0,
                    np.full((1,) * 6, signal, dtype=complex), False,
                )) / 2e6
                up = pump / C["area"] * C["pump_section"] / es.photon(C["pump_wavelength"])
                down = signal / C["area"] * C["signal_section"] / es.photon(C["signal_wavelength"])
                with self.subTest(upper=upper, pump=pump, signal=signal):
                    wanted = es.three_level_fractions(up, down, upper, C["lifetime"])
                    np.testing.assert_allclose([1 - found.sum(), *found[:2]], wanted, atol=2e-6)
                    self.assertLess(np.max(abs(found[2:])), 1e-6)
                    wrong = es.three_level_fractions(1.01 * up, down, upper, C["lifetime"])
                    self.assertGreater(np.max(abs(found[:2] - wrong[1:])), 1e-4)

    def test_pump_alone(self):
        """[C] fig. 2.5.  The error is that of an Euler step, predicted by its own formula, and nothing else."""
        for pump in (0.1e-3, 1e-3, 5e-3, 20e-3):
            z, coarse = run.cornell(pump, 0.0, 10.0, 250, 5)[:2]
            fine = run.cornell(pump, 0.0, 10.0, 500, 5)[1]
            exact = es.pump_alone(z, pump, PUMP_SAT, ALPHA)
            law = np.append(0, es.euler_pump_error(z[1:], 10 / 500, pump, PUMP_SAT, ALPHA))
            limit = run.settled(coarse, fine)
            with self.subTest(pump=pump):
                self.assertLess(np.max(abs(fine - exact)) / pump, 6e-3)
                self.assertLess(np.max(abs(fine - exact - law)) / pump, 1e-4)
                self.assertLess(np.max(abs(limit - exact)) / pump, 2e-4)
                for wrong in (es.pump_alone(z, pump, 2 * PUMP_SAT, ALPHA), es.pump_alone(z, pump, PUMP_SAT, 1.05 * ALPHA)):
                    self.assertGreater(np.max(abs(limit - wrong)) / pump, 5e-4)

    def test_pump_and_signal(self):
        """[C] fig. 2.7, 15 m, from the weak signal to the emptied pump."""
        for pump in (20e-3, 100e-3):
            z, *coarse = run.cornell(pump, 1e-6, 15.0, 600, 5)[:3]
            fine = run.cornell(pump, 1e-6, 15.0, 1200, 5)[1:3]
            limit = run.settled(coarse, fine)[:, 1:] / pump
            exact = np.array([run.exact(pump, 1e-6, x) for x in z[1:]]).T / pump
            with self.subTest(pump=pump):
                self.assertLess(np.max(abs(limit - exact)), 1e-3)
                wrong = np.array([es.two_level_output([pump, 1e-6], run.SCALE, [ALPHA, GAIN], [0, 1.02 * GAIN], x)[0] for x in z[1:]]).T / pump
                self.assertGreater(np.max(abs(limit - wrong)), 5e-3)
                gained, lost = limit[1, -1] - 1e-6 / pump, 1 - limit[0, -1]
                self.assertLess(gained / lost, es.quantum_limit(C["pump_wavelength"], C["signal_wavelength"]))

    def test_direction_of_the_pump(self):
        """Without spontaneous emission a pump from the far end gives the same output [S]: adaptive route, by shooting.

        The other route goes back and forth without damping.  In a saturated fibre it hops for ever between two
        answers, here about half and nearly twice the right one, and says so (the source too).
        """
        wanted = run.exact(50e-3, 1e-3, 6.0)[1]
        coarse, fine = (run.cornell(0.0, 1e-3, 6.0, steps, counter=50e-3, adaptive=True)[2][-1] for steps in (150, 300))
        self.assertLess(abs(run.settled(coarse, fine) / wanted - 1), 5e-4)
        with self.assertWarnsRegex(RuntimeWarning, "doesn't converge"):
            stuck = run.cornell(0.0, 1e-3, 6.0, 60, counter=50e-3)[2][-1]
        self.assertGreater(abs(stuck / wanted - 1), 0.3)

    def test_preparation_from_a_data_sheet(self):
        """Ion density from an absorption in dB/m, and overlap of a Gaussian mode with the core."""
        with tempfile.TemporaryDirectory() as folder:
            table = "".join(f"{w * 1e-9:.3e}, 1.0e-24, 6.0e-25\n" for w in range(850, 1201))
            (Path(folder) / "Liekki Yb_AV_20160530.txt").write_text(table)
            sim = run.cornell_settings(1.0, 1, 0.1, wavelength=1030e-9)[1]
            ions = run.cornell_ions(0.0, 1, 1.0)
            ions.update(
                core_diameter=6.0, cladding_diameter=125.0, core_NA=0.12, absorption_wavelength_to_get_N_total=920.0, absorption_to_get_N_total=0.55,
                pump_wavelength=976.0, memory_limit=1e9,
            )
            ready = gain_medium.gain_info({}, sim, ions, np.array([[1030.0]]), cross_section_folder=folder)
        share = np.pi * 3.0**2 * ready["overlap_factor"]["pump"]
        self.assertAlmostEqual(es.decibels(ready["N_total"] * 1e18 * 1e-24 * share), 0.55, 9)
        v = np.pi * 6.0 / 1.030 * 0.12
        width = 3.0 * (0.616 + 1.66 / v**1.5 + 0.987 / v**6)  # Whitley's width
        self.assertAlmostEqual(ready["overlap_factor"]["signal"] * np.pi * 3.0**2, es.gaussian_overlap(3.0, width), 12)
        self.assertGreater(abs(ready["overlap_factor"]["signal"] * np.pi * 3.0**2 - es.gaussian_overlap(3.0, 1.02 * width)), 0.01)

    def test_gain_that_sees_the_energy(self):
        """Gain model 1: flat gain by the Lambert function, then a 40 nm Gaussian gain that narrows the spectrum."""
        points, dt, length, saturation = 1024, 0.05, 4.0, 1e-9
        t = (np.arange(points) - points // 2) * dt
        offset = 2 * np.pi * np.fft.fftfreq(points, dt * 1e-12)
        for fwhm, width in ((4e-6, 1.0), (40e-9, 0.3)):
            field = 10 * np.exp(-(t**2) / (2 * width**2))
            start = abs(np.fft.ifft(field)) ** 2 * points * dt * 1e-12
            spectra = [abs(np.fft.ifft(run.cornell_saturated(field, dt, length, 2.3, fwhm, saturation, length / n))) ** 2 * points * dt * 1e-12 for n in (200, 400)]
            limit = run.settled(*spectra)
            exact = es.saturated_spectrum(start, es.gaussian_gain(offset, C["signal_wavelength"], 2.3, fwhm), saturation, length)
            with self.subTest(fwhm=fwhm):
                self.assertLess(np.max(abs(limit - exact)) / exact.max(), 2e-4)
                flat = es.saturated_energy(length, start.sum(), saturation, 2.3)
                (self.assertLess if fwhm > 1e-6 else self.assertGreater)(abs(limit.sum() / flat - 1), 5e-4)
                wrong = es.saturated_spectrum(start, es.gaussian_gain(offset, C["signal_wavelength"], 2.3, fwhm), 2 * saturation, length)
                self.assertGreater(np.max(abs(limit - wrong)) / exact.max(), 0.1)

    def test_default_saturation_energy(self):
        """h nu A t_rep/(sigma tau): the pulse energy whose average is the saturation power."""
        given = {"betas": np.zeros((2, 1)), "MFD": 10.0, "gain_tau": 10e-3, "t_rep": 1e-7, "gain_cross_section": 1.2e-24}
        fibre, _ = load_default_GMMNLSE_propagate(given, {"lambda0": 1550e-9, "gain_model": 1.0}, "single_mode")
        wanted = es.pulse_saturation_energy(1550e-9, np.pi * 5e-6**2, 10e-3, 1.2e-24, 1e-7)
        self.assertLess(abs(np.ravel(fibre["saturation_energy"])[0] * 1e-9 / wanted - 1), 2e-5)  # source: h = 6.626e-34

    def test_spontaneous_emission(self):
        """The power array holds two polarisations, n_sp (G-1) h nu each.  So does the scalar field, which has one.

        One transverse mode and two levels only: the multimode and multi-level branches are not compared.
        """
        (coarse, _), (fine, field) = run.cornell_noise(40), run.cornell_noise(80)
        self.assertLess(abs(run.settled(coarse, fine) / 2 - 1), 0.01)
        scatter = 4 / math.sqrt(511)
        self.assertLess(abs(field / fine - 1), scatter)  # difference with the source: 3 dB too much in the field
        self.assertGreater(abs(field - 1), 3 * scatter)


class PyLaserPulseAmplifier(unittest.TestCase):
    def test_fibre_of_the_course(self):
        """Area and overlap imposed, fixed-step solver (5 mm, then 2.5 mm)."""
        for pump, signal, length in ((50e-3, 1e-6, 2.0), (50e-3, 1e-3, 6.0)):
            coarse, fine = (np.array(run.pylaserpulse(pump, signal, length, finer=k)[:2]) for k in (1, 2))
            limit, exact = run.settled(coarse, fine), run.exact(pump, signal, length)
            with self.subTest(signal=signal, length=length):
                np.testing.assert_allclose(limit, exact, atol=0, rtol=2e-4)
                if signal < 1e-5:  # saturated, the first-order term nearly cancels
                    self.assertAlmostEqual((coarse / exact - 1)[1] / (fine / exact - 1)[1], 2, delta=0.02)
                wrong = es.two_level_output([pump, signal], run.SCALE, [ALPHA, GAIN], [0, 1.01 * GAIN], length)[0]
                self.assertGreater(np.max(abs(limit / wrong - 1)), 1e-3)

    def test_photons_are_not_conserved(self):
        """Difference with the source: each wave drives the ions over its own mode area, without its overlap.

        One pump photon then gives (overlap x area) of the signal over that of the
        pump, 1.6 signal photon for a 2.9 um core: more light leaves than enters.
        """
        pump, signal, length = 0.1, 1e-3, 10.0
        left, out, fibre, _ = run.pylaserpulse(pump, signal, length, geometry="own")
        ratio = run.own_geometry(fibre)
        photons = (out - signal) / (pump - left) / es.quantum_limit(C["pump_wavelength"], C["signal_wavelength"])
        np.testing.assert_allclose(out, run.own_exact(fibre, pump, signal, length)[1], rtol=1e-3)
        self.assertGreater(photons, 1.5)
        self.assertLess(photons, ratio[1] / ratio[0])
        self.assertGreater(out + left, pump + signal)
        self.assertGreater(out / run.own_exact(fibre, pump, signal, length, conserved=True)[1], 1.5)

    def test_overlap_along_a_line(self):
        """Difference with the source: field summed along a radius, erf(a/w), for the power over the disc, 1 - exp(-2 a^2/w^2)."""
        _, _, fibre = run.doped_fibre(1.0, 0.1, geometry="own")
        for found, area in ((fibre.signal_overlaps[0], fibre.signal_mode_area_shift[0]), (fibre.pump_overlaps[32], fibre.pump_mode_area[32])):
            width = math.sqrt(area / np.pi)
            self.assertLess(abs(found - erf(run.CORE / 2 / width)), 4e-3)  # half a sample at the centre
            self.assertGreater(abs(found - es.gaussian_overlap(run.CORE / 2, width)), 0.015)

    def test_step_of_the_co_pumped_route(self):
        """Difference with the source: the step follows the Kerr effect only, so it grows without limit for weak light."""
        loss = []
        for length in (2.0, 8.0):
            out = run.pylaserpulse(50e-3, 1e-6, length, both_ways=False)[1]
            loss.append(decibels(out / run.exact(50e-3, 1e-6, length)[1]))
        self.assertLess(loss[0], -0.2)
        self.assertLess(loss[1], -3)
        steady = run.pylaserpulse(50e-3, 1e-6, 8.0)[1]
        self.assertLess(abs(decibels(steady / run.exact(50e-3, 1e-6, 8.0)[1])), 0.1)

    def test_gain_along_the_pulse(self):
        """Difference with the source: the depletion lacks the factor g (1/m), so it is right for g = 1 /m only.

        Small pulse, 1e-4 of the saturation energy: the source keeps the first power of the energy only.
        """
        _, _, fibre = run.doped_fibre(1.0, 0.05, window=8e-12)
        saturation = es.PLANCK * es.LIGHT / C["signal_wavelength"] * C["area"] / (2 * C["signal_section"])
        self.assertLess(abs(float(fibre.Esat[0]) / saturation - 1), 1e-12)
        for gain in (0.5, 1.0, 20.0):
            passed, found = run.pylaserpulse_depletion(gain)
            exact = es.gain_along_the_pulse(passed, 1.0, math.exp(2.0))
            with self.subTest(gain=gain):
                self.assertLess(abs(math.log(found[0] / found[1]) / math.log(exact[0] / exact[1]) * gain - 1), 3e-3)

    def test_spontaneous_emission(self):
        """Already known (OPT-12): 2 pi times n_sp (G-1) photons per mode."""
        draws = np.array([[run.pylaserpulse_noise(k, seed=seed)[0] for k in (1, 2)] for seed in range(16)])
        found = run.settled(draws[:, 0], draws[:, 1]) / (2 * np.pi)
        spread = np.std(found, ddof=1) / math.sqrt(len(found))
        self.assertLess(spread, 0.025)
        self.assertLess(abs(np.mean(found) - 1), 4 * spread)


if __name__ == "__main__":
    unittest.main()
