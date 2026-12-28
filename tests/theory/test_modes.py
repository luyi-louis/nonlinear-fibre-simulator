"""Guided modes, Gaussian beams, rods, lenses and speckle: ported functions against exact solutions.

First half: the formulas of modes_solutions.py checked on their own, printed formulas and pocket numbers.
Second half: the ports, absolute values, no fit and no rescaling.  ``near`` also refuses wrong physics.
Tests named ``difference`` pin a point where the original and the exact solution part, as we read them: the formula must be refused.
"""

import math
import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.io import savemat
from scipy.signal import convolve2d

from fibre_simulator.compat import pygrin, pyspeckle
from fibre_simulator.compat.cornell import beam_metrics, example_beam_metrics, fibre_building as cornell_building
from fibre_simulator.compat.cornell import fibre_profiles as cornell_profiles, spatial, spatial_helpers
from fibre_simulator.compat.laserbeamsize import analysis, gaussian, m2_fit
from fibre_simulator.compat.pylaserpulse import abstract_bases
from fibre_simulator.compat.pylaserpulse.bessel_mode_solver import bessel_mode_solver
from fibre_simulator.compat.pyraytrace import geometry, paraxial, paraxial_optics, paraxial_planes, paraxial_system
from fibre_simulator.compat.pyraytrace import prism as geometric_prism
from fibre_simulator.compat.pyraytrace import refraction, sphere, thin_lens
from tests.theory import modes_solutions as ms


class NotPublished:
    """In place of a module of the port of GMMNLSE-Solver, whose source has no licence: what needs it is skipped."""

    def __getattr__(self, name):
        raise unittest.SkipTest("the port of GMMNLSE-Solver is not in the public version")


try:
    from fibre_simulator.compat.gmmnlse import coupling, fibre_parameter_scripts as scripts, fibre_profiles, modes
    from fibre_simulator.compat.gmmnlse import spatial as gmmnlse_spatial
    SVMODES = (modes.svmodes, cornell_building.svmodes)
except ModuleNotFoundError:
    coupling = scripts = fibre_profiles = modes = gmmnlse_spatial = NotPublished()
    SVMODES = (cornell_building.svmodes,)

mp.mp.dps = 30


class Case(unittest.TestCase):
    def near(self, found, wanted, tolerance, wrong=()):
        """|found - wanted| <= tolerance x largest |wanted|, and every ``wrong`` answer is refused."""
        found, wanted = np.asarray(found), np.asarray(wanted)
        self.assertEqual(found.shape, wanted.shape)
        size = np.max(np.abs(wanted))
        gap = np.max(np.abs(found - wanted)) / size
        self.assertLessEqual(gap, tolerance)
        for other in wrong:
            self.assertGreater(np.max(np.abs(found - np.asarray(other))) / size, tolerance, "wrong physics accepted")
        return gap


# =========================================================== the formulas on their own
class StepIndexFormulas(Case):
    def test_profile_solves_the_radial_equation(self):
        """[G] 6.35 and 6.36 to 1e-20, then continuity of R and R' at r = a."""
        big_v = mp.mpf("8")
        for l, m, u, v in ms.lp_modes(8.0):
            f = lambda x: x * mp.besselj(l - 1, x) * mp.besselk(l, mp.sqrt(big_v**2 - x * x)) + mp.sqrt(big_v**2 - x * x) * mp.besselk(l - 1, mp.sqrt(big_v**2 - x * x)) * mp.besselj(l, x)
            u = mp.findroot(f, mp.mpf(u))
            v = mp.sqrt(big_v**2 - u * u)
            inside, outside = (lambda r: mp.besselj(l, u * r)), (lambda r: mp.besselj(l, u) / mp.besselk(l, v) * mp.besselk(l, v * r))
            for part, r, sign in ((inside, mp.mpf("0.6"), u**2), (outside, mp.mpf("1.4"), -(v**2))):
                left = r**2 * mp.diff(part, r, 2) + r * mp.diff(part, r) + (sign * r**2 - l**2) * part(r)
                self.assertLess(abs(left), 1e-12 * float(abs(part(r))) + 1e-15)
            self.assertLess(abs(mp.diff(inside, 1) - mp.diff(outside, 1)), 1e-12)
        self.assertGreater(abs(f(u * mp.mpf("1.001"))), 1e6 * abs(f(u)))  # 0.1 % off is not a root

    def test_cut_offs_and_count(self):
        """[G] fig. 6.8 and [P] slide 26: one more mode at 2.405, 3.832 (two families), 5.136, 5.520."""
        np.testing.assert_allclose([ms.cut_offs(1, 1)[0], ms.cut_offs(0, 2)[1], ms.cut_offs(2, 1)[0], ms.cut_offs(3, 1)[0], ms.cut_offs(1, 2)[1]], [2.405, 3.832, 3.832, 5.136, 5.520], atol=5e-4)
        self.assertEqual([ms.number_of_modes(x) for x in (2.40, 2.41, 3.83, 3.84, 5.13, 5.14, 5.53)], [1, 3, 3, 6, 6, 8, 10])

    def test_closed_integrals(self):
        for l, m, u, v in ms.lp_modes(6.0):
            self.near(ms.lp_norm(l, u, v), ms._radial(lambda r: ms.lp_profile(r, l, u, v) ** 2 * r, v), 1e-10, [ms.lp_norm(l, u * 1.01, v)])
        l, m, u, v = ms.lp_modes(2.2)[0]
        slope = lambda r: (-u * ms.jv(1, u * r)) if r < 1 else -v * ms.jv(0, u) / ms.kv(0, v) * ms.kv(1, v * r)
        definition = math.sqrt(2 * ms.lp_norm(0, u, v) / ms._radial(lambda r: slope(r) ** 2 * r, v))
        self.near(ms.petermann(u, v), definition, 1e-9, [ms.best_gaussian(2.2)[0]])

    def test_effective_area_of_a_gaussian(self):
        """Same quadrature on exp(-r^2/w^2): pi w^2; and cos^2 costs 3/2."""
        found = 2 * np.pi * quad(lambda r: np.exp(-2 * r * r) * r, 0, 9)[0] ** 2 / quad(lambda r: np.exp(-4 * r * r) * r, 0, 9)[0]
        self.near(found, np.pi, 1e-12)
        angle = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        self.near(np.mean(np.cos(angle) ** 2) ** 2 / np.mean(np.cos(angle) ** 4), 2 / 3, 1e-12)


class ParabolicFormulas(Case):
    def test_modes_solve_the_equation(self):
        """[G] TD 7 eq. 6 with gamma from eq. 17; Laguerre-Gauss modes in the cylindrical form."""
        w = mp.mpf("1.3")
        for n in range(5):
            f = lambda x: mp.hermite(n, mp.sqrt(2) * x / w) * mp.exp(-((x / w) ** 2))
            x = mp.mpf("0.37")
            self.assertLess(abs(mp.diff(f, x, 2) + (2 * (2 * n + 1) / w**2 - 4 * x**2 / w**4) * f(x)), 1e-15)
            self.near(ms.hermite_gauss(0.37, n, 1.3) / ms.hermite_gauss(0.9, n, 1.3), float(f(x) / f(mp.mpf("0.9"))), 1e-12)
        for p, l in ((0, 0), (1, 0), (0, 2), (2, 1)):
            f = lambda r: r**l * mp.laguerre(p, l, 2 * r**2 / w**2) * mp.exp(-((r / w) ** 2))
            r = mp.mpf("0.8")
            left = mp.diff(f, r, 2) + mp.diff(f, r) / r + (4 * (2 * p + l + 1) / w**2 - 4 * r**2 / w**4 - l**2 / r**2) * f(r)
            self.assertLess(abs(left), 1e-15)
            power = 2 * np.pi * quad(lambda r: ms.laguerre_gauss(r, p, l, 1.3) ** 2 * r, 0, 12)[0]
            self.near(power, 1.0, 1e-9)

    def test_propagation_constant(self):
        """[G] TD 7 eq. 17: w^4 = 4 a^2 / (k0^2 n1^2 2 Delta) makes the two equations agree."""
        k, n1, a, d = 2 * np.pi / 0.85, 1.46, 25.0, 0.01
        w = ms.parabolic_width(a, k * n1 * a * math.sqrt(2 * d))
        for order in (0, 3, 18):
            self.near(ms.parabolic_beta(order, k, n1, a, d) ** 2, (k * n1) ** 2 - 4 * (order + 1) / w**2, 1e-13, [(k * n1) ** 2 - 4 * order / w**2])
        slope = float(mp.diff(lambda x: x * n1 * mp.sqrt(1 - 8 * mp.sqrt(mp.mpf(2) * d) / (x * n1 * a)), k))
        self.near(ms.parabolic_group_delay(3, k, n1, a, d), slope, 1e-12)

    def test_overlaps(self):
        for orders in ((0, 0, 0, 0), (0, 0, 1, 1), (0, 0, 0, 2), (1, 1, 2, 2), (3, 1, 2, 2)):
            whole = quad(lambda x: np.prod([ms.hermite_gauss(x, n, 1.3) for n in orders]), -10, 10, epsabs=1e-13)[0]
            self.assertAlmostEqual(ms.four_mode_overlap(orders, 1.3), whole, 12)
        unit = ms.four_mode_overlap((0, 0, 0, 0), 1.0)
        self.near([ms.four_mode_overlap(o, 1.0) / unit for o in ((0, 0, 1, 1), (1, 1, 1, 1), (0, 0, 0, 2))], [1 / 2, 3 / 4, -1 / (2 * math.sqrt(2))], 1e-13)

    def test_offset_launch_is_a_poisson_law(self):
        d, w = 1.7, 1.2
        for n in range(4):
            field = quad(lambda x: ms.hermite_gauss(x, n, w) * ms.hermite_gauss(x - d, 0, w), -12, 12, epsabs=1e-13)[0]
            self.near(ms.offset_launch(n, d, w), field**2, 1e-9, [ms.offset_launch(n, d * 1.01, w)])

    def test_lattice_constant(self):
        """The three-point oscillator solved as a tridiagonal matrix: the error constant is the predicted one."""
        w, h = 1.0, 0.05
        x = np.arange(-120, 121) * h
        matrix = np.diag(-2 / h**2 - 4 * x**2 / w**4) + np.diag(np.full(240, 1 / h**2), 1) + np.diag(np.full(240, 1 / h**2), -1)
        rise = np.sort(np.linalg.eigvalsh(matrix))[::-1][:3] + np.array([2, 6, 10])
        self.near(rise, [ms.lattice_shift(n, 0, h, w) - ms.lattice_shift(0, 0, h, w) / 2 for n in range(3)], 6 * h**2, [np.zeros(3)])


class BeamFormulas(Case):
    def test_gaussian_beam_solves_the_paraxial_equation(self):
        k, zr = mp.mpf("4.1"), mp.mpf("2.3")
        field = lambda r, z: mp.exp(1j * k * r**2 / (2 * (z - 1j * zr))) / (z - 1j * zr)
        r, z = mp.mpf("0.7"), mp.mpf("1.9")
        left = mp.diff(lambda s: field(s, z), r, 2) + mp.diff(lambda s: field(s, z), r) / r + 2j * k * mp.diff(lambda s: field(r, s), z)
        self.assertLess(abs(left), 1e-15)
        q, lam = ms.q_in(1.0, 0.5, 3.0), 0.5
        self.near(ms.width_of(q, lam), math.sqrt(1 + (3 * lam / np.pi) ** 2), 1e-14)

    def test_splices(self):
        """[G] 6.80 to 6.82, and a mixed case against a double sum over the plane."""
        k, w = 5.9, 5.2
        self.near(ms.splice(w, w, gap=60, wavenumber=k), 1 / (1 + (60 / (k * w**2)) ** 2), 1e-13)
        self.near(ms.splice(w, w, offset=1.5), math.exp(-((1.5 / w) ** 2)), 1e-13)
        self.near(ms.splice(w, w, tilt=0.03, wavenumber=k), math.exp(-((k * w * 0.03) ** 2) / 4), 1e-13)
        x = np.arange(-160, 160) * 0.2
        X, Y = np.meshgrid(x, x)
        q1 = 60 - 1j * k * w**2 / 2
        one = np.exp(1j * k * (X**2 + Y**2) / (2 * q1))
        two = np.exp(-((X - 1.5) ** 2 + Y**2) / 4.0**2 + 1j * k * 0.03 * X)
        whole = abs(np.sum(one * two)) ** 2 / np.sum(abs(one) ** 2) / np.sum(abs(two) ** 2)
        self.near(ms.splice(w, 4.0, 1.5, 0.03, 60, k), whole, 1e-10, [ms.splice(w, 4.0, 1.5, -0.03 * 1.01, 60, k)])

    def test_truncated_image(self):
        level = 0.03
        edge = math.sqrt(-math.log(level) / 2)
        second = quad(lambda r: math.exp(-2 * r * r) * r**3, 0, edge)[0] / quad(lambda r: math.exp(-2 * r * r) * r, 0, edge)[0]
        self.near(ms.truncated_width(level), math.sqrt(2 * second), 1e-12, [1.0])

    def test_rod_lens_and_prism(self):
        g, z, n0 = 0.36, 3.0, 1.6
        self.near(ms.rod(n0, g, z), [[math.cos(g * z), math.sin(g * z) / (n0 * g)], [-n0 * g * math.sin(g * z), math.cos(g * z)]], 1e-13)
        matrix, power = ms.thick_lens(1.5, 100.0, -80.0, 6.0)
        self.near(-matrix[1, 0], power, 1e-13, [(1.5 - 1) * (1 / 100 + 1 / 80)])
        self.near(ms.sphere_crossing(1e-4, 1.5, 50.0), 1.5 * 50 / 0.5, 1e-9)  # n R/(n - 1)
        angles = np.linspace(0.6, 1.2, 60001)
        self.near(np.min(ms.prism_deviation(angles, math.radians(60), 1.5)), ms.minimum_deviation(math.radians(60), 1.5), 1e-9, [math.radians(60) * 0.5])

    def test_speckle_laws(self):
        for p in (0.0, 0.5, 0.999999):
            strong, weak = (1 + p) / 2, max((1 - p) / 2, 1e-12)
            if p == 0:
                density = lambda s: 4 * s * math.exp(-2 * s)
            else:
                density = lambda s: (math.exp(-s / strong) - math.exp(-s / weak)) / (strong - weak)
            self.near(ms.intensity_law(1.3, p), quad(density, 1.3, 60, epsabs=1e-13)[0], 1e-8, [ms.intensity_law(1.3 * 1.01, p)])
            spread = quad(lambda s: (s - 1) ** 2 * density(s), 0, 60, epsabs=1e-12, limit=300)[0]
            self.near(ms.speckle_contrast(p), math.sqrt(spread), 1e-6)
        mask = np.zeros(4096)
        mask[:300] = 1
        self.near(ms.slit_correlation(np.arange(40), 300, 4096), abs(np.fft.fft(mask)[:40]) ** 2 / 300**2, 1e-12)
        y, x = np.ogrid[-512:512, -512:512]
        disc = (x * x + y * y <= 200**2).astype(float)
        exact = abs(np.fft.fft2(disc)[0, :12]) ** 2 / disc.sum() ** 2
        self.near(ms.disc_correlation(np.arange(12), 400, 1024), exact, 5e-3, [ms.disc_correlation(np.arange(12), 404, 1024)])
        moved = [np.sum(disc * np.roll(disc, s)) ** 2 / disc.sum() ** 2 for s in (0, 100, 300)]
        self.near(ms.shifted_disc_correlation(np.array([0, 0.25, 0.75])), moved, 5e-3)


class WhereAPrintedFormulaReadsDifferently(Case):
    def test_marcuse_coefficient_of_6_79(self):
        """[G] p. 87 prints 1.65 and "better than 1 % for 1.2 < V < 4": true with 1.619, false with 1.65."""
        values = np.array([1.2, 1.5, 1.8, 2.0, 2.2, 2.405, 3.0, 4.0])
        best = np.array([ms.best_gaussian(x)[0] for x in values])
        self.assertLess(np.max(abs(ms.marcuse(values) / best - 1)), 0.01)
        self.assertGreater(np.max(abs(ms.marcuse(values, 1.65) / best - 1)), 0.016)

    def test_rudolph_neumann_coefficient_of_td_6(self):
        """[G] p. 158 prints a slope of 1 and "better than 0.2 % for 1.5 < V < 2.5": 0.25 % with 0.996, 1.1 % with 1."""
        values = np.linspace(1.5, 2.5, 41)
        exact = np.array([ms.normalised_constant(*ms.lp_modes(x)[0][2:]) for x in values])
        self.assertLess(np.max(abs(ms.rudolph_neumann(values) / exact - 1)), 0.0026)
        self.assertGreater(np.max(abs(ms.rudolph_neumann(values, 1.0) / exact - 1)), 0.01)

    def test_multimode_delay_of_page_77(self):
        """46 ns/km is printed for n1 = 1.5; 6.56 gives 44.5, and 46.0 for the n1 = 1.45 of TD 6."""
        delay = lambda n1: 0.2**2 / (2 * n1 * ms.LIGHT) * 1e12
        self.assertAlmostEqual(delay(1.5), 44.5, 1)
        self.assertAlmostEqual(delay(1.45), 46.0, 1)

    def test_number_of_modes_of_slide_26(self):
        """[P] V = 38.25: 372 modes exactly.  V^2/4 gives 366; the second rule of the slide, its "about 300", is 20 % low."""
        self.assertEqual(ms.number_of_modes(38.25), 372)
        self.assertLess(abs(38.25**2 / 4 / 372 - 1), 0.02)
        self.assertGreater(abs((2 + 4 * 38.25**2 / np.pi**2) / 2 / 372 - 1), 0.19)

    def test_laguerre_gauss_constant_of_11_38(self):
        """[B] p. 173: with exp(-i m theta) the factor (1 + delta_0m) leaves half the power when m = 0."""
        for p, m, power in ((0, 0, 0.5), (1, 0, 0.5), (0, 1, 1.0), (1, 2, 1.0)):
            printed = lambda r: ms.laguerre_gauss(r, p, m, 1.0) / math.sqrt(1 + (m == 0))
            self.near(2 * np.pi * quad(lambda r: printed(r) ** 2 * r, 0, 12)[0], power, 1e-9)


class NumbersToCheckWithAPocketCalculator(Case):
    def test_guided_optics(self):
        v = ms.normalised_frequency(5, 0.6, 1.461, 1.458)
        self.assertAlmostEqual(v, 4.90, 2)  # TD 5, [G] p. 153
        self.assertEqual([m[:2] for m in ms.lp_modes(v)], [(0, 1), (0, 2), (1, 1), (2, 1)])
        self.assertAlmostEqual(v**2 / 2, 2 * ms.number_of_modes(v), 1)  # 12.0 against 12
        self.assertAlmostEqual(ms.normalised_frequency(30, 1.55, 1.5, 1.5 * math.sqrt(1 - 0.002)), 8.158, 3)  # TD 8
        self.assertAlmostEqual(math.degrees(2 * math.asin(1.46 * math.sqrt(0.02))), 24, 0)  # [G] p. 62

    def test_waveguide_dispersion_of_td_6(self):
        """[G] p. 158, question 2b: -lambda/(4 pi^2 a^2 n1 c) gives -3.03 and -3.61 ps/nm/km; exact: -2.22 and -3.73."""
        for wavelength, short, exact in ((1.3e-6, -3.03, -2.22), (1.55e-6, -3.61, -3.73)):
            self.assertAlmostEqual(-wavelength / (4 * np.pi**2 * 25e-12 * 1.45 * ms.LIGHT) * 1e6, short, 2)
            self.assertAlmostEqual(ms.waveguide_dispersion(5e-6, wavelength, 1.45, 0.002) * 1e6, exact, 2)

    def test_parabolic_fibre_of_td_7(self):
        k, n1, a, d = 2 * np.pi / 0.85, 1.46, 25.0, 0.01
        v = k * n1 * a * math.sqrt(2 * d)
        self.assertAlmostEqual(v, 38.16, 2)
        n2 = n1 * math.sqrt(1 - 2 * d)
        self.assertGreater(ms.parabolic_beta(18, k, n1, a, d), k * n2)  # question 11: m + n <= 18
        self.assertLess(ms.parabolic_beta(19, k, n1, a, d), k * n2)

    def test_data_sheets_of_the_appendix(self):
        """[G] p. 131: 8.2 um core, 0.36 %, 9.2 and 10.4 um; HI 1060: 5.3 um, NA 0.14, 5.9 and 6.2 um."""
        index = 1.4682 * math.sqrt(2 * 0.0036)
        for core, aperture, wavelength, printed, margin in ((8.2, index, 1.31, 9.2, 0.4), (8.2, index, 1.55, 10.4, 0.8), (5.3, 0.14, 0.98, 5.9, 0.3), (5.3, 0.14, 1.06, 6.2, 0.3)):
            v = np.pi * core * aperture / wavelength
            self.assertLess(abs(core * ms.best_gaussian(v)[0] - printed), margin)


# =========================================================================== the ports
TD8 = dict(radius=30.0, wavelength=1.55, n1=1.5, n2=1.5 * math.sqrt(1 - 0.002))  # [G] p. 165, V = 8.158


def td8_modes():
    v = ms.normalised_frequency(TD8["radius"], TD8["wavelength"], TD8["n1"], TD8["n2"])
    return v, sorted(ms.lp_modes(v), key=lambda mode: mode[2])


def grid(points, window):
    x = np.arange(-points / 2, points / 2) * window / points
    return x, np.meshgrid(x, x)


def averaged_step(points, window, radius, n1, n2, parts=64):
    """Adapter: the step with each edge pixel filled in proportion (the ports' own grid, centred on a pixel)."""
    h = window / points
    x, (X, Y) = grid(points, window)
    distance = np.hypot(X, Y)
    eps = np.where(distance < radius, n1**2, n2**2)
    inner = ((np.arange(parts) + 0.5) / parts - 0.5) * h
    for i, j in np.argwhere(abs(distance - radius) < h):
        share = np.mean((x[j] + inner[:, None]) ** 2 + (x[i] + inner) ** 2 < radius**2)
        eps[i, j] = n2**2 + share * (n1**2 - n2**2)
    return eps, h


class StepIndexFibre(Case):
    def solver(self, big_v):
        ratio = 1e-6  # weak guidance: n1^2 - n2^2 = 1e-6, a = 1
        found = bessel_mode_solver(1.0, 10.0, math.sqrt(1 + ratio), 1.0, 2 * np.pi * 1e-3 / big_v)
        found.solve()
        return found

    def test_bessel_solver_of_pylaserpulse(self):
        """u of every LP mode at V = 8.158 ([G] fig. 6.7), beta, and the count along [P] slide 26."""
        v, exact = td8_modes()
        found = bessel_mode_solver(TD8["radius"], 62.5, TD8["n1"], TD8["n2"], TD8["wavelength"])
        found.solve()
        self.assertAlmostEqual(found.V, v, 12)
        self.assertEqual(found.num_modes, ms.number_of_modes(v))
        order = np.argsort(found.u_arr, kind="stable")
        wanted = np.array([m[2] for m in exact for _ in range(1 if m[0] == 0 else 2)])
        self.near(found.u_arr[order], wanted, 2e-9, [wanted * 1.01])  # it rounds its roots to 1e-9
        neff = found.beta_arr[order] * TD8["wavelength"] / (2 * np.pi)
        self.near(neff, ms.effective_index(wanted, np.sqrt(v**2 - wanted**2), TD8["n1"], TD8["n2"]), 1e-12)
        for big_v in (1.0, 2.40, 2.42, 3.80, 4.90, 6.0, 10.0):
            self.assertEqual(self.solver(big_v).num_modes, ms.number_of_modes(big_v), big_v)

    def test_bessel_solver_misses_a_mode_born_just_before(self):
        """Difference, harmless: its scan stops 1e-4 V short of V, so any mode with b < 2e-4 is absent (LP02 up to V = 3.92)."""
        for big_v in (3.84, 3.90, 3.95):
            b = min(ms.normalised_constant(*mode[2:]) for mode in ms.lp_modes(big_v))
            self.assertEqual(ms.number_of_modes(big_v) - self.solver(big_v).num_modes, int(b < 2e-4), big_v)

    def test_bessel_profiles(self):
        v, exact = td8_modes()
        found = bessel_mode_solver(TD8["radius"], 62.5, TD8["n1"], TD8["n2"], TD8["wavelength"])
        found.solve()
        r = np.linspace(0, 60, 301)
        found.make_modes(r, 17)
        for column in range(17):
            l, u, w = found.m_arr[column], found.u_arr[column], found.w_arr[column]
            self.near(found.modes[:, column], ms.lp_profile(r / 30, l, u, w), 1e-12, [ms.lp_profile(r / 30.3, l, u, w)])

    def test_finite_difference_solvers_second_order(self):
        """Edge pixels averaged: error in b = -0.038 (dx/a)^2, constant from perturbation theory within 20 %."""
        v, exact = td8_modes()
        span = TD8["n1"] ** 2 - TD8["n2"] ** 2
        l, m, u, w = exact[0]
        constant = ms.averaged_step_shift(u, w)
        for solve in SVMODES:
            errors = []
            for points in (32, 64, 128):
                eps, h = averaged_step(points, 120.0, 30.0, TD8["n1"], TD8["n2"])
                np.random.seed(1)
                neff = solve(TD8["wavelength"], TD8["n1"], 3, h, h, eps, "0000", "scalar")[1]
                errors.append((neff[0] ** 2 - TD8["n2"] ** 2) / span - ms.normalised_constant(u, w))
            steps = np.array([32, 64, 128]) / 4.0  # a / dx
            np.testing.assert_allclose(np.log2(np.divide(errors[:-1], errors[1:])), 2, atol=0.15)
            self.near(np.array(errors)[2] * steps[2] ** 2, constant, 0.2, [-constant, 2 * constant, constant / 2])

    def test_finite_difference_solvers_on_their_own_staircase(self):
        """Their pixels are all or nothing: the error follows the area of the lit pixels, first order at worst.

        What is left after that known area is second order: under 0.1 (dx/a)^2 (Cornell: 0.4, it smears by a pixel).
        """
        v, exact = td8_modes()
        l, m, u, w = exact[0]
        aperture = TD8["n1"] ** 2 - TD8["n2"] ** 2
        for points in (48, 64, 128):
            clad = float(fibre_profiles._sellmeier_index(1.55))
            eps, _, h = fibre_profiles.build_step(1.55, points, 120.0, 30.0, {"ncore_diff": math.sqrt(clad**2 + aperture) - clad})
            other, _, _ = cornell_profiles.build_step(points, 120.0, 30.0, 200.0, (TD8["n1"], TD8["n2"], TD8["n2"]))
            for solve, profile, base, rest in ((modes.svmodes, eps, clad**2, 0.1), (cornell_building.svmodes, other, TD8["n2"] ** 2, 0.4)):
                np.random.seed(1)
                neff = solve(1.55, math.sqrt(np.max(profile)), 1, h, h, profile, "0000", "scalar")[1][0]
                error = (neff**2 - base) / aperture - ms.normalised_constant(u, w)
                excess = np.sum(profile - base) / aperture * (h / 30) ** 2 - np.pi
                self.assertLess(abs(error - ms.misfit_area_shift(excess, u, w)), rest * (h / 30) ** 2)
                self.assertLess(abs(error), 6e-3)

    def test_all_modes_of_figure_6_8(self):
        """The 17 modes at the dashed line of [G] fig. 6.8 (V = 8.16), in order, b within 3e-3 at dx = a/32."""
        v, exact = td8_modes()
        eps, h = averaged_step(128, 120.0, 30.0, TD8["n1"], TD8["n2"])
        wanted = [ms.normalised_constant(m[2], m[3]) for m in exact for _ in range(1 if m[0] == 0 else 2)]
        for solve in SVMODES:
            np.random.seed(1)
            neff = np.sort(solve(1.55, TD8["n1"], 17, h, h, eps, "0000", "scalar")[1])[::-1]
            self.near((neff**2 - TD8["n2"] ** 2) / (TD8["n1"] ** 2 - TD8["n2"] ** 2), wanted, 3e-3, [np.roll(wanted, 1)])

    def test_effective_area_through_the_files(self):
        """solve_for_modes then calc_SRSK_tensors of GMMNLSE, step fibre of [G] p. 131 at 1550 nm."""
        aperture = 1.4682 * math.sqrt(2 * 0.0036)
        clad = float(fibre_profiles._sellmeier_index(1.55))
        l, m, u, w = ms.lp_modes(2 * np.pi * 4.1 * aperture / 1.55)[0]
        wanted = ms.effective_area(0, u, w) * 4.1**2
        with tempfile.TemporaryDirectory() as folder:
            np.random.seed(1)
            scripts.solve_for_modes(
                lambda0=1550e-9, lrange=0, num_modes=1, radius=4.1, folder_name="F", Nx=256, spatial_window=41.0,
                profile_function=fibre_profiles.build_step, extra_params={"ncore_diff": math.sqrt(clad**2 + aperture**2) - clad}, root=folder, ispc=True,
            )
            found = scripts.calc_SRSK_tensors(modes_list=(1,), Nx=256, gpu_yes=0, single_yes=0, dir_prefix="F", lambda0="1550", radius="4.1", root=folder, ispc=True)
        self.near(found["Aeff"] * 1e12, wanted, 5e-3, [wanted * 1.01, np.pi * (4.1 * 0.9) ** 2])

    def test_mode_area_of_pylaserpulse(self):
        """Its Petermann formula holds within 1 % for 1.5 < V < 2.5 as published; taking pi w^2 for the area is a choice."""
        formula = abstract_bases.fibre_base.Petermann_II
        for big_v in (1.5, 2.0, 2.4, 2.5):
            l, m, u, w = ms.lp_modes(big_v)[0]
            self.near(formula(big_v), ms.petermann(u, w), 0.01, [ms.petermann(u, w) * 1.03])
        excess = [np.pi * formula(x) ** 2 / ms.effective_area(*ms.lp_modes(x)[0][:1], *ms.lp_modes(x)[0][2:]) - 1 for x in (2.0, 2.4, 4.6)]
        np.testing.assert_allclose(excess, [0.024, -0.008, -0.131], atol=1.5e-3)

    def test_group_delay_and_waveguide_dispersion(self):
        """[G] TD 6: exact b(V) written in the files of both codes, their beta_1 and beta_2 read back."""
        a, n1, n2 = 5.0, 1.45, 1.45 * math.sqrt(1 - 0.012)  # LP11 guided too
        speed = ms.LIGHT * 1e-6  # um/ps... times 1: um and ps

        def beta(omega, l):
            k = omega / speed
            mode = next(m for m in ms.lp_modes(k * a * math.sqrt(n1**2 - n2**2)) if m[:2] == (l, 1))
            return k * ms.effective_index(mode[2], mode[3], n1, n2)

        centre, step = 2 * np.pi * speed / 1.55, 2 * np.pi * speed / 1.55 * 0.02
        weights1, weights2 = np.array([-1, 9, -45, 0, 45, -9, 1]) / 60, np.array([2, -27, 270, -490, 270, -27, 2]) / 180
        exact = np.array([[np.dot(w, [beta(centre + s * step, l) for s in range(-3, 4)]) / step**o for l in (0, 1)] for o, w in ((1, weights1), (2, weights2))])
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "Fibers", "F").mkdir(parents=True)
            omega, wavelengths, _ = scripts._frequency_grid(20, 1550e-9, 180e-9)
            _, ascending = cornell_building._ascending_grid(20, 1550e-9, 20.0)
            for mode, l in ((1, 0), (2, 1)):
                for x in wavelengths:
                    neff = beta(2 * np.pi * speed / x, l) * x / (2 * np.pi)
                    savemat(f"{folder}/Fibers/F/radius5boundary0000fieldscalarmode{mode}wavelength{round(x * 1000)}.mat", {"neff": neff})
                for x in ascending:
                    neff = beta(2 * np.pi * speed / x, l) * x / (2 * np.pi)
                    savemat(f"{folder}/Fibers/F/mode{mode}wavelength{round(x * 10000)}.mat", {"neff": neff})
            first = scripts.calc_dispersion(Nf=20, lambda0_build=1550e-9, lambda0_disp=1550e-9, lrange=180e-9, modes_list=(1, 2), radius=5, folder_name="Fibers/F", root=folder, ispc=True)["betas"]
            second = cornell_building.calc_dispersion((1, 2), "F", 20, 1550e-9, 20.0, "narrowband", 7, 4, root=folder)["betas"]
        delay, spread = exact[0] * 1e6, exact[1] * 1e6  # ps/m and ps^2/m; the files hold fs/mm and fs^2/mm
        lag = delay[1] - delay[0]
        self.near(first[1, 1], lag, 1e-4, [-lag, lag * 1.01])  # GMMNLSE keeps differences to mode 1
        self.near(second[1], delay, 1e-6, [delay[::-1]])
        for found in (first, second):
            self.near(found[2] / 1000, spread, 5e-3, [-spread, spread * 1.02])


class ParabolicFibre(Case):
    """Fibre of [G] TD 7: 850 nm, n1 = 1.46, Delta = 0.01, a = 25 um, V = 38.16, w = 5.72 um."""

    K, N1, A, D = 2 * np.pi / 0.85, 1.46, 25.0, 0.01
    V = K * N1 * A * math.sqrt(2 * D)
    W = ms.parabolic_width(A, V)

    def solve(self, solver, points, count=10):
        x, (X, Y) = grid(points, 48.0)
        h = x[1] - x[0]
        eps = self.N1**2 * (1 - 2 * self.D * (X**2 + Y**2) / self.A**2)
        np.random.seed(2)
        profiles, neff = solver(0.85, self.N1, count, h, h, eps, "0000", "scalar")
        return x, h, profiles, (self.K * neff) ** 2

    def test_equally_spaced_groups(self):
        """beta of groups of 1, 2, 3, 4 modes ([G] TD 7 eq. 17).  What is left is the grid: known constant."""
        orders = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        exact = ms.parabolic_beta(orders, self.K, self.N1, self.A, self.D) ** 2
        spacing = exact[0] - exact[1]
        for solver in SVMODES:
            left = []
            for points in (64, 128):
                _, h, _, found = self.solve(solver, points)
                self.near(found - (self.K * self.N1) ** 2, exact - (self.K * self.N1) ** 2, 0.008 * (64 / points) ** 2, [-(orders + 1.5) * spacing])
                grid_free = sorted((ms.parabolic_beta(m + n, self.K, self.N1, self.A, self.D) ** 2 + ms.lattice_shift(m, n, h, self.W) for m in range(4) for n in range(4 - m)), reverse=True)
                left.append(np.max(abs(found - grid_free)))
                self.near(found - exact, np.array(grid_free) - exact, 0.01 * (64 / points) ** 2, [2 * (np.array(grid_free) - exact)])
            self.assertAlmostEqual(np.log2(left[0] / left[1]), 4, delta=0.2)  # next order of the same series

    def test_group_velocity_is_common(self):
        """[G] TD 7 question 10: groups 0 and 3 are 10 ps/km apart, group 18 is 0.25 ns/km late; 49 ns/km for a step ([G] 6.56)."""
        delays = [ms.parabolic_group_delay(o, self.K, self.N1, self.A, self.D) / ms.LIGHT * 1e15 for o in (0, 3, 18)]
        self.near([delays[1] - delays[0], delays[2] - delays[0]], [10.08, 245.7], 1e-3)
        self.assertAlmostEqual(self.N1 * self.D / ms.LIGHT * 1e12, 48.7, 1)

    def test_profiles(self):
        for solver in SVMODES:
            x, h, profiles, _ = self.solve(solver, 128, 1)
            field = ms.hermite_gauss(x, 0, self.W)
            wanted = np.outer(field, field) / np.max(field) ** 2
            self.near(abs(profiles[:, :, 0]), wanted, 1e-3, [np.outer(field, field) ** 1.02 / np.max(field) ** 2.04])

    def test_index_profile_functions(self):
        """build_GRIN squares a parabola in n, the course has the parabola in n^2: quartic remainder, first order."""
        clad = float(fibre_profiles._sellmeier_index(0.85))
        gap, core = 0.0147, clad + 0.0147
        eps, x, h = fibre_profiles.build_GRIN(0.85, 192, 60.0, 25.0, {"ncore_diff": gap, "alpha": 2})
        other, _, _ = cornell_profiles.build_GRIN(192, 60.0, 25.0, 200.0, (core, clad, clad), 2)
        delta = gap / core  # same curvature at the centre
        w = ms.parabolic_width(25.0, self.K * core * 25.0 * math.sqrt(2 * delta))
        exact = ms.parabolic_beta(0, self.K, core, 25.0, delta) ** 2
        quartic = (self.K * gap / 25.0**2) ** 2 * w**4 / 2
        for profile, solver, tolerance in ((eps, modes.svmodes, 1e-3), (other, cornell_building.svmodes, 3e-3)):
            np.random.seed(2)
            neff = solver(0.85, core, 1, h, h, profile, "0000", "scalar")[1][0]
            wanted = exact + quartic + ms.lattice_shift(0, 0, h, w)
            self.near((self.K * neff) ** 2 - (self.K * core) ** 2, wanted - (self.K * core) ** 2, tolerance, [exact * 1.0 - (self.K * core) ** 2 + 0.01 * (exact - (self.K * core) ** 2)])

    def test_nonlinear_tensors(self):
        """All 1296 coefficients S_klmn of the six first Hermite-Gauss modes against closed integrals, both codes."""
        orders = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
        points = 128
        x, _ = grid(points, 48.0)
        line = [ms.four_mode_overlap(o, self.W) for o in np.ndindex(3, 3, 3, 3)]
        line = np.reshape(line, (3, 3, 3, 3))
        across, along = np.array(orders).T
        wanted = line[np.ix_(across, across, across, across)] * line[np.ix_(along, along, along, along)]
        self.assertAlmostEqual(1 / wanted[0, 0, 0, 0], np.pi * self.W**2, 9)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "Fibers", "F").mkdir(parents=True)
            for mode, (m, n) in enumerate(orders, 1):
                profile = np.outer(ms.hermite_gauss(x, n, self.W), ms.hermite_gauss(x, m, self.W))
                content = {"phi": profile / np.max(abs(profile)), "x": x.reshape(1, -1)}
                savemat(f"{folder}/Fibers/F/radius25boundary0000fieldscalarmode{mode}wavelength850.mat", content)
                savemat(f"{folder}/Fibers/F/mode{mode}wavelength8500.mat", content)
            first = scripts.calc_SRSK_tensors(modes_list=range(1, 7), Nx=points, gpu_yes=0, single_yes=0, dir_prefix="Fibers/F", lambda0="850", radius="25", root=folder, ispc=True)
            single = scripts.calc_SRSK_tensors(modes_list=range(1, 7), Nx=points, gpu_yes=0, linear_yes=0, dir_prefix="Fibers/F", lambda0="850", radius="25", root=folder, ispc=True)
            second = cornell_building.calc_SRSK_tensors(range(1, 7), points, False, "F", 850e-9, root=folder)
        for found, tolerance in ((first["SR"], 1e-12), (first["SK"], 1e-12), (second["SR"], 1e-12), (single["SR"], 1e-5), (single["SK"] * 1.5, 1e-5)):
            self.near(found * 1e-12, wanted, tolerance, [wanted * 1.01, np.moveaxis(wanted, 0, 1) * 2])

    def test_dispersion_of_the_groups(self):
        """beta_1 of LP11 minus LP01 read back by GMMNLSE from exact neff files: 1e-3 of a ps/m."""
        speed = ms.LIGHT * 1e-6
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "F").mkdir()
            _, wavelengths, _ = scripts._frequency_grid(20, 850e-9, 100e-9)
            for mode in (1, 2):
                for x in wavelengths:
                    neff = ms.parabolic_beta(mode - 1, 2 * np.pi / x, self.N1, self.A, self.D) * x / (2 * np.pi)
                    savemat(f"{folder}/F/radius25boundary0000fieldscalarmode{mode}wavelength{round(x * 1000)}.mat", {"neff": neff})
            found = scripts.calc_dispersion(lambda0_build=850e-9, lambda0_disp=850e-9, lrange=100e-9, modes_list=(1, 2), folder_name="F", root=folder, ispc=True)["betas"]
        exact = [ms.parabolic_beta(1, self.K, self.N1, self.A, self.D) - ms.parabolic_beta(0, self.K, self.N1, self.A, self.D)]
        self.near(found[0, 1] / 1000, exact[0], 1e-7, [exact[0] * 1.01])  # 1/mm
        lag = (ms.parabolic_group_delay(1, self.K, self.N1, self.A, self.D) - ms.parabolic_group_delay(0, self.K, self.N1, self.A, self.D)) / speed * 1e6
        self.near(found[1, 1], lag, 2e-3, [-lag, 2 * lag])


class CouplingBetweenFibres(Case):
    def gaussian(self, x, w, offset=0.0):
        X, Y = np.meshgrid(x, x)
        return np.exp(-((X - offset) ** 2 + Y**2) / w**2)

    def test_splice_losses(self):
        """[G] 6.80 to 6.82 and a change of mode size, field written on the grid, no interpolation needed."""
        x, (X, Y) = grid(200, 80.0)
        w, k = 5.2, 2 * np.pi * 1.45 / 1.55
        cases = {
            "size": (self.gaussian(x, 4.0), dict(w2=4.0)),
            "offset": (self.gaussian(x, w, 2.0), dict(offset=2.0)),
            "tilt": (self.gaussian(x, w) * np.exp(1j * k * 0.02 * X), dict(tilt=0.02)),
            "gap": (np.exp(1j * k * (X**2 + Y**2) / (2 * (100 - 1j * k * w**2 / 2))), dict(gap=100)),
        }
        for name, (field, change) in cases.items():
            with self.subTest(name):
                found = abs(coupling.calc_mode_coupling_matrix(x, self.gaussian(x, w), x, field)[0, 0]) ** 2
                setting = dict(w1=w, w2=w, wavenumber=k) | change
                key = next(iter(change))
                self.near(found, ms.splice(**setting), 1e-9, [ms.splice(**(setting | {key: change[key] * 1.01}))])

    def test_two_different_grids(self):
        """The finer grid is read by straight lines: loss of order (dx)^2 on the coarse side."""
        errors = []
        for points in (100, 200):
            fine, _ = grid(points, 40.0)
            wide, _ = grid(101, 80.0)
            found = coupling.calc_mode_coupling_matrix(fine, self.gaussian(fine, 5.2), wide, self.gaussian(wide, 4.0))[0, 0] ** 2
            errors.append(abs(found / ms.splice(5.2, 4.0) - 1))
        self.assertLess(errors[0], (0.4 / 4.0) ** 2)
        self.assertLess(errors[1], (0.2 / 4.0) ** 2)

    def test_offset_launch_into_a_parabolic_fibre(self):
        """[S] slide 20, [P] slides 35 and 46: a matched beam off axis fills the groups by a Poisson law."""
        x, (X, Y) = grid(160, 60.0)
        h, w, offset = x[1] - x[0], 5.72, 6.0
        orders = [(m, n) for total in range(5) for m, n in ((total - i, i) for i in range(total + 1))]
        stack = np.stack([np.outer(ms.hermite_gauss(x, n, w), ms.hermite_gauss(x, m, w)) for m, n in orders], axis=2)
        beam = self.gaussian(x, w, offset) * math.sqrt(2 / np.pi) / w
        group = np.array([m + n for m, n in orders])
        wanted = [ms.offset_launch(g, offset, w) for g in range(5)]
        wrong = [ms.offset_launch(g, offset * 1.01, w) for g in range(5)]
        powers = {
            "GMMNLSE": coupling.calc_mode_coupling_matrix(x, beam, x, stack)[:, 0] ** 2,
            "Cornell": spatial.decompose_into_modes(False, stack, beam[None], h, "")[0] ** 2,
        }
        for name, power in powers.items():
            self.near([power[group == g].sum() for g in range(5)], wanted, 1e-11, [wrong])

    def test_back_to_space(self):
        """Modal amplitudes to field and back: the exact shifted beam, less the groups above 4."""
        x, _ = grid(160, 60.0)
        h, w = x[1] - x[0], 5.72
        stack = np.stack([np.outer(ms.hermite_gauss(x, 0, w), ms.hermite_gauss(x, m, w)) for m in range(12)], axis=2)
        beam = self.gaussian(x, w, 2.0) * math.sqrt(2 / np.pi) / w
        sent = spatial.decompose_into_modes(False, stack, beam[None], h, "")
        self.near(spatial_helpers.recompose_into_space(False, stack, sent, "")[0], beam, 1e-9, [beam * 1.01])
        self.near(gmmnlse_spatial.recompose_into_space(stack, h, sent)[:, :, 0], beam, 1e-9, [beam * 1.01])


class GaussianBeams(Case):
    LAM, W0 = 1.55e-6, 100e-6

    def test_free_space(self):
        for quality in (1.0, 3.0):
            zr = ms.rayleigh(self.W0, self.LAM, quality)
            self.near(gaussian.z_rayleigh(self.W0, self.LAM, quality), zr, 1e-14)
            for z in (-0.03, 0.01, 0.4):
                q = ms.q_in(self.W0, self.LAM, z, quality)
                w = ms.width_of(q, self.LAM, quality)
                self.near(gaussian.beam_radius(self.W0, self.LAM, z + 0.1, 0.1, quality), w, 1e-13, [ms.width_of(ms.q_in(self.W0, self.LAM, z * 1.01, quality), self.LAM, quality)])
                self.near(gaussian.curvature(self.W0, self.LAM, z + 0.1, 0.1, quality), ms.curvature_of(q), 1e-13, [-ms.curvature_of(q)])
        self.near(gaussian.divergence(self.W0, self.LAM), 2 * self.LAM / (np.pi * self.W0), 1e-14, [self.LAM / (np.pi * self.W0)])  # full angle, twice [B] 11.46
        self.near(gaussian.gouy_phase(self.W0, self.LAM, 0.03), -math.atan(0.03 / ms.rayleigh(self.W0, self.LAM)), 1e-14)  # sign of [B] 11.45
        self.near(gaussian.focused_diameter(0.05, self.LAM, 0.004), 2 * self.LAM * 0.05 / (np.pi * 0.002), 1e-14)
        self.near(gaussian.beam_parameter_product(2 * self.LAM / (np.pi * self.W0), 2 * self.W0)[0], self.LAM / np.pi, 1e-14)

    def test_through_a_lens(self):
        """[B] 12.38 with a thin lens.  Port convention: the waist before the lens has a negative distance."""
        for before, focal, quality in ((0.3, 0.05, 1.0), (0.02, 0.05, 1.0), (1.0, 0.2, 4.0)):
            q = ms.through(ms.thin_lens(focal), ms.q_in(self.W0, self.LAM, before, quality))
            waist = math.sqrt(-q.imag * quality * self.LAM / np.pi)
            self.near(gaussian.image_distance(self.W0, self.LAM, -before, focal, quality), -q.real, 1e-12, [1 / (1 / focal - 1 / before)])
            self.near(gaussian.magnification(self.W0, self.LAM, -before, focal, quality), waist / self.W0, 1e-12, [abs(focal / (before - focal))])
            behind = np.array([2 * waist, -q.real, 2 * waist / -q.imag, quality, -q.imag])
            back, _ = gaussian.artificial_to_original(behind, np.zeros(5), focal)
            zr = ms.rayleigh(self.W0, self.LAM, quality)
            for found, wanted in zip(back, (2 * self.W0, before, 2 * self.W0 / zr, quality, zr)):
                self.near(found, wanted, 1e-11)

    def test_quality_factor_fit(self):
        """Exact diameters of modes n = 0, 1, 3 in, M^2 = 1, 3, 7 out."""
        zr = ms.rayleigh(self.W0, self.LAM)
        z = np.linspace(-3, 3, 21) * zr + 0.1
        for order in (0, 1, 3):
            quality = ms.quality_factor(order)
            d = 2 * math.sqrt(quality) * np.array([ms.width_of(ms.q_in(self.W0, self.LAM, s - 0.1), self.LAM) for s in z])
            for strict in (False, True):
                found = m2_fit.M2_fit(z, d, self.LAM, strict=strict)[0]
                for value, wanted in zip(found, (2 * self.W0 * math.sqrt(quality), 0.1, 2 * math.sqrt(quality) * self.W0 / zr, quality, zr)):
                    self.near(value, wanted, 1e-8, [wanted * 1.01])

    def image(self, x_order, y_order, width, tilt=0.0, centre=(130.3, 121.7), size=256):
        y, x = np.mgrid[:size, :size] * 1.0
        x, y = x - centre[0], y - centre[1]
        along, across = x * math.cos(tilt) - y * math.sin(tilt), x * math.sin(tilt) + y * math.cos(tilt)
        return (ms.hermite_gauss(along, x_order, width[0]) * ms.hermite_gauss(across, y_order, width[1])) ** 2

    def test_d4_sigma_of_exact_images(self):
        """D4-sigma = 2 w sqrt(2 n + 1); sampling error of a Gaussian is exponentially small."""
        image = self.image(0, 0, (24, 14), 0.5)
        for found in (analysis.basic_beam_size(image), analysis.beam_size(image)):
            self.near(found[:4], [130.3, 121.7, 48, 28], 2e-6, [[130.3, 121.7, 48.5, 28], [130.3, 121.7, 24, 14]])
            self.assertAlmostEqual(found[4], 0.5, 6)
        found = analysis.basic_beam_size(self.image(2, 1, (15, 12)))
        self.near(found[2:4], [30 * math.sqrt(5), 24 * math.sqrt(3)], 1e-9)
        round_image = self.image(0, 0, (20, 20))
        self.near([d.item() for d in beam_metrics.calcMFD(round_image, 0)[:2]], [40, 40], 1e-9, [[20, 20]])
        # Cornell keeps a second calcMFD in its examples: it squares its input, so it wants the field, not the image.
        self.near(example_beam_metrics.calcMFD(np.sqrt(round_image))[:2], [40, 40], 1e-9)
        self.near(example_beam_metrics.calcMFD(round_image)[:2], [40 / math.sqrt(2)] * 2, 1e-9, [[40, 40]])

    def test_background_cut_of_cornell(self):
        """calcMFD drops the pixels under a level: the diameter shrinks by a known factor (2.4 % for 1 %).

        The factor is theory.  Which level it stops at (raised by 1.1 until the ratio exceeds 0.98) is the rule of the source.
        """
        y, x = np.mgrid[:512, :512] - 256.0
        image = np.exp(-2 * (x**2 + y**2) / 50.0**2)
        for level in (1e-3, 0.01):  # it always raises the level once more before it can stop
            found = beam_metrics.calcMFD(image, level)
            wanted = ms.truncated_width(level) if ms.truncated_width(level) > 0.98 else ms.truncated_width(1.1 * level)
            self.near(found[0].item() / 100, wanted, 5e-4, [wanted**2 if level > 1e-3 else wanted * 1.01])

    def test_quality_factor_from_images(self):
        """Images of Hermite and Laguerre-Gauss beams at 21 distances, widths measured, M^2 = 2 n + 1 and 2 p + l + 1."""
        zr = ms.rayleigh(self.W0, self.LAM)
        z = np.linspace(-2.5, 2.5, 21) * zr
        pixel = 6e-6
        sizes = [ms.width_of(ms.q_in(self.W0, self.LAM, s), self.LAM) / pixel for s in z]
        y, x = np.mgrid[:320, :320] - 160.0
        r = np.hypot(x, y)
        cases = (
            (lambda w: (ms.hermite_gauss(x, 2, w) * ms.hermite_gauss(y, 0, w)) ** 2, (5, 1)),
            (lambda w: ms.laguerre_gauss(r, 1, 0, w) ** 2, (3, 3)),
            (lambda w: ms.laguerre_gauss(r, 0, 1, w) ** 2, (2, 2)),
        )
        for shape, wanted in cases:
            widths = np.array([analysis.basic_beam_size(shape(w))[2:4] for w in sizes]) * pixel
            for column, quality in enumerate(wanted):
                self.near(m2_fit.M2_fit(z, widths[:, column], self.LAM)[0][3], quality, 1e-3, [quality * 1.01])

    def test_fibre_mode_seen_by_a_camera(self):
        """D4-sigma of LP01 at V = 2 is 2.6 % above the best Gaussian and 4 % above Petermann: three definitions."""
        l, m, u, v = ms.lp_modes(2.0)[0]
        y, x = np.mgrid[:320, :320] - 160.0
        image = ms.lp_profile(np.hypot(x, y) / 15, 0, u, v) ** 2
        wanted = ms.second_moment_radius(u, v)
        for found in (beam_metrics.calcMFD(image, 0)[0].item() / 30, analysis.basic_beam_size(image)[2] / 30):
            self.near(found, wanted, 1e-4, [ms.best_gaussian(2.0)[0], ms.petermann(u, v)])


class RodsAndLenses(Case):
    N0, PITCH, LENGTH = 1.6, 0.23, 4.0
    G = 2 * np.pi * PITCH / LENGTH

    def test_gradient_index_rod(self):
        args = (self.N0, self.PITCH, self.LENGTH)
        whole = ms.rod(self.N0, self.G, self.LENGTH)
        self.near(pygrin.gradient(self.PITCH, self.LENGTH), self.G, 1e-14)
        for z in (0.7, 4.0):
            self.near(pygrin.ABCD(*args, z), ms.rod(self.N0, self.G, z), 1e-12, [ms.rod(self.N0, self.G * 1.01, z)])
        (a, b), (c, d) = whole
        self.near(pygrin.EFL(*args), -1 / c, 1e-12, [1 / c])
        self.near(pygrin.FFL(*args), d / c, 1e-12, [-d / c])
        self.near(pygrin.BFL(*args), self.LENGTH - a / c, 1e-12, [self.LENGTH + a / c])
        self.near(pygrin.parabolic_profile_index(*args, 0.8), self.N0 * (1 - (self.G * 0.8) ** 2 / 2), 1e-14)
        for distance in (1.0, 5.0, 20.0):  # port convention: an object before the rod has a negative distance
            self.near(pygrin.image_distance(*args, -distance), ms.image_through(whole, distance)[0], 1e-12, [ms.image_through(whole, distance * 1.01)[0]])

    def test_rays_in_the_rod(self):
        z, r = pygrin.meridional_curve(self.N0, self.PITCH, self.LENGTH, 0.3, 0.02)
        wanted = [ms.rod(self.N0, self.G, s) @ [0.3, self.N0 * math.sin(0.02)] for s in z]
        self.near(r, np.array(wanted)[:, 0], 1e-12, [0.3 * np.cos(self.G * z)])

    def test_rod_magnification_difference(self):
        """Difference: image_mag changes the sign of s against image_distance; wrong by 36 % at 1 mm, 8 % at 5 mm."""
        for distance, ratio in ((1.0, 0.6413), (5.0, 0.9162)):
            wanted = ms.image_through(ms.rod(self.N0, self.G, self.LENGTH), distance)[1]
            found = pygrin.image_mag(self.N0, self.PITCH, self.LENGTH, -distance)
            self.assertAlmostEqual(found / wanted, ratio, 4)
            self.near(-pygrin.image_mag(self.N0, self.PITCH, self.LENGTH, distance), wanted, 1e-12)  # both signs turned: right

    def test_rod_image_point_is_out_of_place(self):
        """Difference: the image is inserted before the last point of the ray, so the drawn line goes back."""
        z, _ = pygrin.full_meridional_curve(1.6, 0.23, 4, -5, 0.1, 0.2)
        image = 4 + ms.image_through(ms.rod(1.6, 2 * np.pi * 0.23 / 4, 4), 5)[0]
        self.assertAlmostEqual(z[-2] / image, 1, 9)
        self.assertAlmostEqual(z[-1], 4, 12)
        self.assertLess(z[-1], z[-2])

    def test_rod_aperture_difference(self):
        """Difference: max_angle is the sine of the angle; NA then takes the sine once more."""
        edge = self.N0 / math.cosh(self.G * 0.9)
        aperture = ms.rod_aperture(self.N0, edge)
        self.near(pygrin.max_angle(self.N0, self.PITCH, self.LENGTH, 1.8), aperture, 1e-12, [math.asin(aperture)])
        self.near(pygrin.NA(self.N0, self.PITCH, self.LENGTH, 1.8), math.sin(aperture), 1e-12, [aperture])

    def test_sech_profile_is_not_the_one_of_the_aperture(self):
        """Its index falls to 1, not to 0: curvature (n0^2 - 1)/n0^2 of the one of a rod of gradient alpha."""
        r = 1e-3
        fall = 2 * (1 - pygrin.hyperbolic_secant_profile_index(self.N0, self.G, r) / self.N0) / r**2
        self.near(fall, self.G**2 * (1 - 1 / self.N0**2), 1e-4, [self.G**2])

    def test_paraxial_elements(self):
        self.near(paraxial_optics.ThinLens(f=50).ABCD, ms.thin_lens(50), 1e-14, [ms.thin_lens(-50), ms.thin_lens(50.5)])
        self.near(paraxial_optics.Mirror(R=-80).ABCD, ms.thin_lens(40), 1e-14, [ms.thin_lens(-40)])  # concave: centre on the left
        self.assertTrue(np.array_equal(paraxial.ParaxialElement().ABCD, np.eye(2)))

    def trace(self, elements, height, slope):
        """Drawn ray read back from the figure; there is no other output."""
        import matplotlib.pyplot as plt

        system = paraxial_system.ParaxialSystem()
        for element in elements:
            system.append(element)
        figure = plt.figure()
        system.draw_ray_through_system(paraxial.Ray(height, slope))
        points = [line.get_xydata()[-1] for line in plt.gca().lines]
        plt.close(figure)
        return points[-1]

    def test_two_lenses(self):
        """Object at 60 mm, f = 40 and 25 mm, 90 mm apart: heights by matrices."""
        lens = paraxial_optics.ThinLens
        elements = [paraxial_planes.Object(z=0), lens(z=60, f=40), lens(z=150, f=25), paraxial_planes.Plane(z=200)]
        matrix = ms.gap(50) @ ms.thin_lens(25) @ ms.gap(90) @ ms.thin_lens(40) @ ms.gap(60)
        self.near(self.trace(elements, 1.0, 0.02), [200, (matrix @ [1.0, 0.02])[0]], 1e-12)
        self.near(self.trace(elements, 1.0, 0.02)[1], (matrix @ [1.0, 0.02])[0], 1e-12, [(matrix @ [1.0, 0.0202])[0]])

    def test_first_element_difference(self):
        """Difference: the first element of a system never acts; a lens alone in front of a screen does not focus."""
        found = self.trace([paraxial_optics.ThinLens(z=0, f=40), paraxial_planes.Plane(z=40)], 1.0, 0.0)
        self.assertEqual(found[1], 1.0)  # parallel ray, focal plane: 0 is right

    def bend(self, incidence, before, after):
        out = refraction.refract(np.array([0, math.sin(incidence), math.cos(incidence)]), np.array([0, 0, 1.0]), before, after)
        self.assertAlmostEqual(np.linalg.norm(out), 1, 12)
        return math.atan2(out[1], out[2])

    def test_snell_difference(self):
        """Difference: refract uses n_t/n_i for n_i/n_t.  30 degrees from air to glass 1.5: 48.6 for 19.5 degrees."""
        for incidence in (0.1, math.radians(30)):
            right = ms.refraction_angle(incidence, 1, 1.5)
            self.assertAlmostEqual(self.bend(incidence, 1, 1.5), ms.refraction_angle(incidence, 1.5, 1), 12)
            self.assertGreater(abs(self.bend(incidence, 1, 1.5) - right), 0.05)
            self.assertAlmostEqual(self.bend(incidence, 1.5, 1), right, 12)  # indices exchanged: the vector form is right
        self.assertLess(refraction.refract(np.array([0, math.sin(1.0), math.cos(1.0)]), np.array([0, 0, 1.0]), 1, 1.5)[2], 0)  # reflected from air to glass

    def test_sphere_and_its_focus(self):
        """Distances and normals are exact; with the indices exchanged the ray crosses the axis where it must."""
        for height in (0.5, 10.0):
            ray = geometry.Ray((0, height, -100.0), (0, 0, 1.0))
            ball = sphere.Sphere((0, 0, 50.0), 50.0, 1.5)
            ray.move(ball.distance(ray))
            self.assertAlmostEqual(ray.xyz[2], 50 - math.sqrt(2500 - height**2), 10)
            wanted = ms.sphere_crossing(height, 1.5, 50.0)
            crossing = lambda direction: ray.xyz[2] - ray.xyz[1] * direction[2] / direction[1]
            self.near(crossing(ball.refract(ray, outside=False)), wanted, 1e-10, [1.5 * 50 / 0.5 * 1.01])
            self.assertLess(crossing(ball.refract(ray, outside=True)), 0)  # as delivered the glass surface diverges

    def test_prism(self):
        """Minimum deviation 37.18 degrees (60 degrees, n = 1.5), entrance and exit calls exchanged for the difference above."""
        apex, index = math.radians(60), 1.5
        left = geometry.Plane((0, 0, 0), np.array([0, math.sin(apex / 2), -math.cos(apex / 2)]))
        right = geometry.Plane((0, 0, 0), np.array([0, math.sin(apex / 2), math.cos(apex / 2)]))
        base = geometry.Plane((0, -10.0, 0), np.array([0, -1.0, 0]))
        block = geometric_prism.Prism(left, right, base, index)
        lowest = ms.minimum_deviation(apex, index)
        self.assertAlmostEqual(math.degrees(lowest), 37.18, 2)
        for incidence in ((lowest + apex) / 2, 0.7, 1.1):
            angle = incidence - apex / 2  # upwards from the axis
            ray = geometry.Ray((0, -5.0, -5 * math.tan(apex / 2)), (0, math.sin(angle), math.cos(angle)))
            ray.uvw = block.refract(ray, outside=False)
            ray.move(block.distance(ray))
            out = block.refract(ray, outside=True)
            turned = angle - math.atan2(out[1], out[2])
            self.near(turned, ms.prism_deviation(incidence, apex, index), 1e-10, [ms.prism_deviation(incidence, apex, 1.515)])

    def test_geometric_thin_lens_difference(self):
        """Difference: the ray through the centre of the lens must go straight on; the returned cosine is 0.707."""
        self.assertAlmostEqual(thin_lens.ThinLens(100.0, 0.0).refract(geometry.Ray((0, 0, 0), (0, 0, 1.0))), math.sqrt(0.5), 12)


class Speckle(Case):
    """Statistical limits: 4 standard errors of the mean over the draws, nothing else."""

    def draws(self, count, make):
        np.random.seed(20261226)
        return [make() for _ in range(count)]

    def within(self, samples, wanted, wrong=()):
        samples = np.asarray(samples)
        error = 4 * np.std(samples, axis=0, ddof=1) / math.sqrt(len(samples))
        self.assertTrue(np.all(abs(np.mean(samples, axis=0) - wanted) <= error), (np.mean(samples, axis=0), wanted, error))
        for other in wrong:
            self.assertTrue(np.any(abs(np.mean(samples, axis=0) - other) > error), "wrong physics accepted")

    def mixtures(self, polarisation, count=400):
        """Port pattern, its two parts (same random numbers), and the polarisation the mixture really has."""
        for seed in range(count):
            np.random.seed(seed)
            first, second = (pyspeckle.create_exponential((128, 128), 1) for _ in range(2))
            np.random.seed(seed)
            strong, weak = (1 + polarisation) / 2 * np.mean(first), (1 - polarisation) / 2 * np.mean(second)
            yield pyspeckle.create_exponential((128, 128), 1, polarization=polarisation), first, second, (strong - weak) / (strong + weak)

    def test_polarised_pattern(self):
        """400 draws: contrast 1, law exp(-I).  The whole period is kept, so 1/N of the N phasors is in the theory."""
        levels, n = np.array([0.1, 0.5, 1.0, 2.0, 4.0]), np.pi * 64**2
        images = self.draws(400, lambda: pyspeckle.create_exponential((128, 128), 1))
        self.within([np.std(i) / np.mean(i) for i in images], ms.speckle_contrast(1, n), [0.995, ms.speckle_contrast(0)])
        self.within([[np.mean(i > level * np.mean(i)) for level in levels] for i in images], np.exp(-levels), [np.exp(-levels * 1.01), ms.intensity_law(levels, 0)])

    def test_partly_polarised_difference(self):
        """Difference: each part is divided by its own maximum before the sum, so P = 0 gives 8 % rms of polarisation.

        Contrast 0.7096 for 0.7071.  60 draws do not see it, 400 do.  The polarisation really obtained explains it all.
        """
        levels, n = np.array([0.1, 0.5, 1.0, 2.0, 4.0]), np.pi * 64**2
        contrast = lambda image: np.std(image) / np.mean(image)
        shares = lambda image: np.array([np.mean(image > level * np.mean(image)) for level in levels])
        for asked in (0.5, 0):
            left, law, found, repaired, obtained = [], [], [], [], []
            for image, first, second, real in self.mixtures(asked):
                found.append(contrast(image))
                obtained.append(real)
                left.append(found[-1] - ms.speckle_contrast(real, n))
                law.append(shares(image) - ms.intensity_law(levels, abs(real)))
                repaired.append(contrast((1 + asked) / 2 * first / np.mean(first) + (1 - asked) / 2 * second / np.mean(second)))
            self.within(left, 0.0)
            self.within(law, np.zeros(5))
            self.within(repaired, ms.speckle_contrast(asked, n))  # divided by the means instead: right
            if asked == 0:
                error = np.std(found) / 20
                self.assertGreater(np.mean(found) - ms.speckle_contrast(0, n), 4 * error)
                self.assertAlmostEqual(np.sqrt(np.mean(np.square(obtained))), 0.084, 2)
        np.random.seed(5)
        image = pyspeckle.create_exponential((64, 64), 2, polarization=0)
        np.random.seed(5)
        self.assertTrue(np.array_equal(pyspeckle.create_unpolarized((64, 64), 2), image))

    def test_grain_size(self):
        """Correlation = squared transform of the pupil: (2 J1(x)/x)^2 for a disc, sines for a square of the same width."""
        lags = np.arange(12)
        for pupil, law, wrong in (("ellipse", ms.disc_correlation, ms.slit_correlation), ("square", ms.slit_correlation, ms.disc_correlation)):

            def correlation():
                image = pyspeckle.create_from_aperture(pupil_mask(pupil), (512, 512))
                spectrum = abs(np.fft.fft2(image / np.mean(image) - 1)) ** 2
                return np.real(np.fft.ifft2(spectrum))[0, lags] / image.size

            def pupil_mask(name):
                y, x = np.ogrid[:512, :512]
                return (x - 64) ** 2 + (y - 64) ** 2 <= 64**2 if name == "ellipse" else (x < 128) & (y < 128)

            wanted = law(lags, 128, 512)
            self.within(self.draws(40, correlation), wanted, [wrong(lags, 128, 512), law(lags, 136, 512)])
        self.assertLess(ms.slit_correlation(4, 128, 512), 1e-30)  # first zero at 4 pixels per grain
        self.assertLess(ms.disc_correlation(1.2197 * 4, 128, 512), 1e-8)

    def test_pixels_per_grain(self):
        """create_exponential itself: grain of 4 pixels, cropped image, products averaged over the pairs that exist."""
        lags = np.arange(1, 8)

        def correlation():
            image = pyspeckle.create_exponential((128, 128), 4)
            return [np.mean(image[:, l:] * image[:, : 128 - l]) / np.mean(image) ** 2 - 1 for l in lags]

        self.within(self.draws(60, correlation), ms.disc_correlation(lags, 128, 512), [ms.slit_correlation(lags, 128, 512), ms.disc_correlation(lags, 128, 480)])

    def test_autocorrelation_function(self):
        """On a cosine of 5 periods the correlation is a closed sum: the missing overlap is part of it."""
        size, a = 200, 2 * np.pi * 5 / 200
        lag = np.arange(size)
        exact = ((size - lag) * np.cos(a * lag) + np.sin(a * (size - lag)) * np.cos(a * (size - 1)) / np.sin(a)) / size
        self.near(pyspeckle.autocorrelation(3 + np.cos(a * lag)), exact, 1e-12, [np.cos(a * lag)])

    def test_local_contrast(self):
        """0, 2, 0, 2...: overall contrast 1 (divided by N), every pair sqrt2 (divided by N - 1)."""
        local, overall = pyspeckle.local_contrast(np.tile([0.0, 2.0], 40), np.ones(2))
        self.near(local, np.full(79, math.sqrt(2)), 1e-12, [np.ones(79)])
        self.assertAlmostEqual(overall, 1.0, 12)

    def test_boiling(self):
        """Correlation = squared overlap of the pupil with itself, 300 draws, pupil as built: 33 samples, soft edge.

        The curve the port returns is the one of an ideal disc: 0.027 too low after 8 of 33 frames, refused here.
        """
        frames = [8, 16, 24]
        y, x = np.mgrid[-16:17, -16:17] / 16.0
        soft = np.array([[1, 4, 1], [4, 12, 4], [1, 4, 1]]) / 32
        pupil = convolve2d((np.hypot(x, y) <= 1).astype(float), soft, mode="same")
        wanted = [(np.sum(pupil[:, k:] * pupil[:, : 33 - k]) / np.sum(pupil**2)) ** 2 for k in frames]
        results = self.draws(300, lambda: pyspeckle.create_boiling_speckle((33, 33), 2, frames=25))
        ideal = results[0][2]
        self.near(ideal, ms.shifted_disc_correlation(np.arange(25) / 33), 1e-12)
        self.within([r[1][frames] for r in results], wanted, [ideal[frames], np.sqrt(wanted)])


if __name__ == "__main__":
    unittest.main()
