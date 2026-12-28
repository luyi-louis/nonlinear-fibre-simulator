"""Gratings, prisms, glass, pulse limits and filters: formulas checked alone, then the ports against them.

Deviation: largest |port - exact| over largest |exact|.  No fit, no gain, no delay and
no phase is adjusted.  Two adapters, both declared where used: codes written for
exp(-i w t) (laserfun, Cornell, pyofss, gnlse) receive and return conjugate fields;
Cornell recentres the pulse after a compressor, so spectral phases are compared by
their second difference, which a delay does not change.
"""

import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest

import mpmath as mp
import numpy as np
from scipy.integrate import quad

from fibre_simulator.compat import cornell
from fibre_simulator.compat.cornell.dispersion_curves import beta_derivatives
from fibre_simulator.compat.cornell.pulse_compressor_search import pulse_compressor
from fibre_simulator.compat.cornell.pulse_compressors import pulse_compressor_single
from fibre_simulator.compat.cornell.chirp import calc_chirp
from fibre_simulator.compat.cornell.dechirping import remove_betans
from fibre_simulator.compat.cornell.pulse_stretchers import (
    pulse_stretcher_addAnomalousDispersion_single,
    pulse_stretcher_addNormalDispersion_single,
)
from fibre_simulator.compat.cornell.spectral_phase import characterize_spectral_phase
from fibre_simulator.compat.cornell.transform_limited import calc_transform_limited
from fibre_simulator.compat.gnlse import envelopes
from fibre_simulator.compat.laserfun import tools as laserfun
from fibre_simulator.compat.laserfun.pulse import Pulse
from fibre_simulator.compat.pylaserpulse import base_components, utils as plp_utils
from fibre_simulator.compat.pylaserpulse.grid import grid as plp_grid
from fibre_simulator.compat.pylaserpulse.pulse import pulse as plp_pulse
from fibre_simulator.compat.pyofss import linearity_conversions as pyofss_conversions
from fibre_simulator.compat.pyofss.domain import Domain
from fibre_simulator.compat.pyofss.filter import Filter
from fibre_simulator.compat.pyofss.gaussian import Gaussian
from fibre_simulator.compat.pyofss.linearity import Linearity
from fibre_simulator.compat.pyofss.sech import Sech
from tests.theory import course_solutions as cs
from tests.theory import gratings_solutions as gs

mp.mp.dps = 40
C = 299792.458  # nm/ps
GLASSES = {"silica": gs.SILICA, "BK7": gs.BK7, "N-SF10": gs.SF10, "sapphire": gs.SAPPHIRE}

# Shared grid (ps): 4096 points over 40 ps, a 50 fs or a 1 ps Gaussian pulse.
N, WINDOW = 4096, 40.0
DT = WINDOW / N
T = (np.arange(N) - N // 2) * DT
W = 2 * np.pi * (np.arange(N) - N // 2) / WINDOW  # rad/ps, rising
SHORT = 0.05 / gs.FWHM_GAUSSIAN

# The grating pair of the tests: 1000 lines/mm, 35 degrees, 5 mm, 1030 nm.
PERIOD, INCIDENCE, GAP, CENTRE = 1e-6, math.radians(35), 5e-3, 1030.0


def deviation(found, exact):
    return float(np.max(abs(np.asarray(found) - exact)) / np.max(abs(np.asarray(exact))))


def to_spectrum(field):
    """Kernel exp(+i w t) with 1/N, rising frequencies: the transform of laserfun, Cornell and pyofss."""
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(np.ravel(field))))


def curvature(before, after, step):
    """Second difference of the phase gained by each frequency over (step dw)^2, in ps^2."""
    ratio = after / before
    turn = ratio[2 * step :] * ratio[: -2 * step] * np.conj(ratio[step:-step]) ** 2
    return np.angle(turn) / (step * (W[1] - W[0])) ** 2


def width(x, power, level=0.5):
    """Outermost crossings of ``level`` times the maximum, straight lines between samples."""
    power = np.asarray(power) / np.max(power) - level
    k = np.flatnonzero(np.diff(np.sign(power)))
    roots = x[k] - power[k] * (x[k + 1] - x[k]) / (power[k + 1] - power[k])
    return roots[-1] - roots[0]


def derivative(function, x, order=1):
    """mpmath's step is absolute: the variable is brought to 1 first."""
    return mp.diff(lambda s: function(s * x), mp.mpf(1), order) / x**order


def quiet(function, *args, **options):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **options)


# ------------------------------------------------------------------------- calls to the ports
def plp_setup(order=2, shape="Gauss", duration=1e-12, chirp=0):
    grid = quiet(plp_grid, 1030e-9, [900e-9, 1200e-9], 40e-12)
    np.random.seed(1)
    return grid, plp_pulse(duration, [1.0, 1.0], shape, 1e6, grid, order=order, chirp=chirp)


def plp_component(grid, width_m=np.inf, order=2, betas=None):
    return base_components.component(0.0, width_m, grid.lambda_c, 1 + 0j, 0.0, 0.0, grid, 0.0, order=order, beta_list=betas)


def plp_noise(grid):
    """Five standard deviations of the noise pyLaserPulse adds to every pulse (a far too weak vacuum, known as OPT-02)."""
    photon = 1.054571817e-34 * 2 * np.pi * gs.LIGHT / grid.lambda_c / (4 * grid.df)
    return 5 * math.sqrt(photon * len(grid.sim_idx) / (2 * np.pi)) * grid.dOmega / grid.points


def grating_curves():
    """GDD after a double pass, along the spectrum of a 50 fs pulse, for each port that applies the full phase."""
    start = np.exp(-(T**2) / (2 * SHORT**2))
    before = to_spectrum(start)
    kept = np.flatnonzero(abs(before)[8:-8] > 5e-3 * abs(before).max())
    kept = kept[8:-8]
    wavelength = 2 * np.pi * C / (W + 2 * np.pi * C / CENTRE)
    found = {}
    for name, kind in (("Cornell, réflexion", "Treacy-r"), ("Cornell, transmission", "Treacy-t"), ("Cornell, ordre 2 seul", "Treacy-beta2")):
        out = pulse_compressor_single(kind, GAP, INCIDENCE, CENTRE, T, start[:, None], PERIOD)
        found[name] = curvature(before, to_spectrum(out), 4)[kept + 4]
    pulse = Pulse("gaussian", CENTRE, 0.05, WINDOW, npts=N)
    inside = pulse.aw.copy()
    laserfun.TreacyCompressor(1e-3 / PERIOD, incident_angle_degrees=35).apply_phase_to_pulse(GAP, pulse)
    found["laserfun"] = curvature(inside, pulse.aw, 4)[kept + 4]
    return wavelength[8:-8][kept], found


def grating_compressor_plp(gap):
    """pyLaserPulse's compressor with perfect mirrors, its announced curve and the curve it applies (ps^2)."""
    grid = quiet(plp_grid, CENTRE * 1e-9, [900e-9, 1200e-9], 40e-12)
    with tempfile.TemporaryDirectory() as folder:
        mirror = Path(folder) / "mirror.dat"
        mirror.write_text("".join(f"{x}, 1.0\n" for x in range(100, 20000, 50)))
        device = base_components.grating_compressor(0.0, np.inf, str(mirror), CENTRE * 1e-9, 1 + 0j, 0.0, 0.0, 0.0, gap, INCIDENCE, 1e-3 / PERIOD, grid)
    device.make_phase()
    phase = np.fft.fftshift(device.phase[0])
    middle = np.arange(grid.midpoint - 400, grid.midpoint + 401)
    turn = phase[middle + 8] * phase[middle - 8] * np.conj(phase[middle]) ** 2
    applied = -np.angle(turn) / (8 * grid.dOmega) ** 2 * 1e24  # it multiplies by exp(-i phi)
    return grid.lambda_window[middle], device.beta_2[middle] * 1e24, applied


def prism_curve():
    """Double pass through two N-SF10 prisms cut at Brewster's angle, 0.3 m between the faces, 800 nm."""
    centre = 800.0
    index = gs.refractive_index(centre * 1e-9, gs.SF10)
    apex = 2 * math.atan(1 / index)
    start = np.exp(-(T**2) / (2 * SHORT**2))
    before = to_spectrum(start)
    out = pulse_compressor_single("prism", 0.3, 0.0, centre, T, start[:, None], apex, "N-SF10")
    power = abs(before) ** 2
    inside = np.flatnonzero(power > power.max() / 1e4)  # the last of these rays touches the second tip
    w = W + 2 * np.pi * C / centre
    line = float(gs.prism_exit_angle(gs.refractive_index(2 * np.pi * C / w[inside[-1]] * 1e-9, gs.SF10), apex, index))
    middle = inside[8:-8]
    return w[middle], curvature(before, to_spectrum(out), 8)[middle - 8], (0.3 / math.cos(line), gs.SF10, apex, centre * 1e-9, line)


def exact_prism_curve(w, setting):
    apexes, glass, apex, centre, line = (mp.mpf(x) if isinstance(x, float) else x for x in setting)
    phase = lambda x: gs.prism_phase(x, apexes, glass, apex, centre, line)
    return np.array([float(2 * derivative(phase, mp.mpf(float(x)) * 10**12, 2)) for x in w]) * 1e24


def grism_curve(kind, incidence, apex):
    """Cornell's grism pair, 600 lines/mm on silica, 5 cm: frequencies (rad/ps), GDD (ps^2), wavelengths at both ends (m)."""
    start = np.exp(-(T**2) / (2 * SHORT**2))
    before = to_spectrum(start)
    inside = np.flatnonzero(abs(before) ** 2 > np.max(abs(before) ** 2) / 1e4)  # Cornell's own limit
    w = W + 2 * np.pi * C / CENTRE
    out = pulse_compressor_single(kind, 0.05, incidence, CENTRE, T, start[:, None], 1e-3 / 600, apex, "silica")
    some = inside[8:-8][::60]
    return w[some], curvature(before, to_spectrum(out), 8)[some - 8], 2 * np.pi * gs.LIGHT / (w[inside[[0, -1]]] * 1e12)


def exact_grism_curve(w, ends, incidence, apex, detached):
    """Double pass, ps^2."""
    phase = lambda x: gs.grism_phase(x, 0.05, mp.mpf(incidence), 1e-3 / 600, apex, gs.SILICA, CENTRE * 1e-9, ends, detached)
    return np.array([float(2 * derivative(phase, mp.mpf(float(x)) * 10**12, 2)) for x in w]) * 1e24


def chirped_outputs(gdd, chirp, tod=0.0):
    """Unit chirped Gaussian of 1 ps after a phase gdd w^2/2 + tod w^3/6, in the course convention exp(+i w t)."""
    t0 = 1 / gs.FWHM_GAUSSIAN
    start = cs.gaussian(T, t0, 1.0, chirp)
    mirrored = np.conj(start)
    found = {}
    pulse = Pulse("gaussian", CENTRE, 1.0, WINDOW, npts=N)
    pulse.at = mirrored
    pulse.chirp_pulse_W(gdd, tod)
    found["laserfun"] = np.conj(pulse.at)
    offset = np.fft.ifftshift(W)[:, None]
    operator, _ = cornell.calc_D_op({"betas": np.array([[0.0], [0.0], [gdd], [tod]])}, {"cs": {"cs": 1}}, N, DT, offset, mirrored[:, None])
    found["Cornell"] = np.conj(np.fft.fft(np.exp(operator[:, 0]) * np.fft.ifft(mirrored)))
    domain = Domain(1, N, WINDOW, 193.1)
    line = Linearity(beta=[0.0, 0.0, gdd, tod])
    line(domain)
    found["pyofss"] = np.conj(line.exp_lin(mirrored.astype(complex), 1.0))
    grid, pulse = plp_setup(chirp=chirp)
    out = plp_component(grid, betas=[gdd * 1e-24, tod * 1e-36]).propagate(pulse).field[0]
    found["pyLaserPulse"] = out
    return t0, {"pyLaserPulse": grid.time_window * 1e12}, found, plp_noise(grid)


# --------------------------------------------------------------- the formulas on their own feet
class FormulasAlone(unittest.TestCase):
    def test_grating_pair(self):
        """The phase L kz against Treacy's ray length, then its derivatives against the two closed forms."""
        gap, period, incidence = mp.mpf("0.005"), mp.mpf("1e-6"), mp.radians(35)
        phase = lambda w: gs.grating_phase(w, gap, period, incidence)
        for wavelength in (980e-9, 1030e-9, 1080e-9):
            w = 2 * mp.pi * gs.LIGHT / mp.mpf(wavelength)
            delay = gs.grating_group_delay(w, gap, period, incidence)
            self.assertLess(abs((derivative(phase, w) + gap * mp.cos(incidence) / gs.LIGHT) / delay - 1), 1e-25)
            for order, formula in ((2, gs.grating_gdd), (3, gs.grating_tod)):
                value = formula(wavelength, float(gap), float(period), float(incidence))
                self.assertLess(abs(float(derivative(phase, w, order)) / value - 1), 1e-12)
            wrong = lambda x: gs.grating_phase(x, gap, period, incidence + mp.mpf("0.01"))
            self.assertGreater(abs(float(derivative(wrong, w, 2)) / gs.grating_gdd(wavelength, 5e-3, 1e-6, float(incidence)) - 1), 0.01)

    def test_glass(self):
        """beta2, beta3, D and slope by hand from Sellmeier, against 40-digit derivatives of n w/c."""
        for glass in GLASSES.values():
            beta = lambda w: gs.refractive_index(2 * mp.pi * gs.LIGHT / w, glass) * w / gs.LIGHT
            spread = lambda x: derivative(beta, 2 * mp.pi * gs.LIGHT / x, 2) * -2 * mp.pi * gs.LIGHT / x**2
            for wavelength in (0.6e-6, 0.8e-6, 1.55e-6):
                x = mp.mpf(wavelength)
                w = 2 * mp.pi * gs.LIGHT / x
                for value, wanted in (
                    (gs.glass_beta2(wavelength, glass), derivative(beta, w, 2)),
                    (gs.glass_beta3(wavelength, glass), derivative(beta, w, 3)),
                    (gs.group_index(wavelength, glass) / gs.LIGHT, derivative(beta, w)),
                    (gs.material_dispersion(wavelength, glass), spread(x)),
                    (gs.dispersion_slope(wavelength, glass), derivative(spread, x)),
                ):
                    self.assertLess(abs(value / float(wanted) - 1), 1e-10)

    def test_printed_material_dispersion(self):
        """[P] p. 92 prints D_M = -(1/c) d2n/dlambda2 : the wavelength is missing, its own first form shows it."""
        x = 1.55e-6
        first = float(derivative(lambda s: gs.refractive_index(s, gs.SILICA) - s * derivative(lambda r: gs.refractive_index(r, gs.SILICA), s), mp.mpf(x))) / gs.LIGHT
        printed = -gs.index_derivatives(x, gs.SILICA)[2] / gs.LIGHT
        self.assertLess(abs(gs.material_dispersion(x, gs.SILICA) / first - 1), 1e-10)
        self.assertLess(abs(printed * x / first - 1), 1e-10)
        self.assertGreater(abs(printed / first), 1e5)

    def test_prism_pair(self):
        """Fork's closed form against the derivative of the exact phase, at Brewster's angle, on either side of zero."""
        for glass, centre in ((gs.SF10, 800e-9), (gs.SILICA, 620e-9)):
            index = gs.refractive_index(mp.mpf(centre), glass)
            apex = 2 * mp.atan(1 / index)
            ray = gs.prism_exit_angle(index, apex, index)
            for beta in (0.0, 0.004, 0.2):
                phase = lambda w: gs.prism_phase(w, mp.mpf("0.6"), glass, apex, centre, ray + beta)
                wanted = float(derivative(phase, 2 * mp.pi * gs.LIGHT / mp.mpf(centre), 2))
                value = gs.prism_gdd_brewster(centre, 0.6, glass, beta)
                self.assertLess(abs(value - wanted), 1e-10 * abs(gs.prism_gdd_brewster(centre, 0.6, glass, 0.0)))
            self.assertLess(gs.prism_gdd_brewster(centre, 0.6, glass, 0.004), 0)  # negative near the tips, as [J] p. 77 says

    def test_grism_pair(self):
        """dphi/dw is the time taken by a ray traced in the plane through the second grism, to a fixed wavefront."""
        along = lambda p, q: p[0] * q[0] + p[1] * q[1]
        minus = lambda p, q: (p[0] - q[0], p[1] - q[1])
        turned = lambda angle: (mp.cos(angle), mp.sin(angle))

        def meet(point, direction, origin, normal):
            length = along(minus(origin, point), normal) / along(direction, normal)
            return length, (point[0] + length * direction[0], point[1] + length * direction[1])

        separation, period, glass, centre = mp.mpf("0.05"), mp.mpf(1) / 600000, gs.SILICA, mp.mpf("1030e-9")
        ends = (1000e-9, 1060e-9)
        for detached, incidence, apex in ((False, mp.radians(20), mp.radians(20)), (True, mp.radians(40), mp.radians(40))):
            phase = lambda x: gs.grism_phase(x, separation, incidence, period, apex, glass, centre, ends, detached)
            sine = lambda x: mp.sin(incidence) - 2 * mp.pi * gs.LIGHT / x / period
            index = lambda x: gs.refractive_index(2 * mp.pi * gs.LIGHT / x, glass)
            wc = 2 * mp.pi * gs.LIGHT / centre
            wedge = mp.asin(sine(wc)) + mp.asin(index(wc) * mp.sin(apex / 2)) if detached else mp.mpf(0)

            def trace(x, tip=None, contact=None):
                n = index(x)
                if detached:
                    inside = apex - mp.asin(mp.sin(wedge - mp.asin(sine(x))) / n)
                else:
                    inside = apex + mp.asin(sine(x) / n)
                leave = mp.asin(n * mp.sin(inside))
                if tip is None:
                    return leave
                air, first = meet((0, 0), turned(leave), (separation, 0), (1, 0))
                crossed, second = meet(first, turned(inside), tip, turned(apex))
                if contact is None:
                    return mp.sqrt(along(minus(second, tip), minus(second, tip)))
                group = n + x * derivative(index, x)
                path = air + group * crossed
                if detached:  # then air again, up to the grating, which stands at an angle to the prism
                    out = apex - (wedge - mp.asin(sine(x)))
                    gap, second = meet(second, turned(out), contact, turned(apex - wedge))
                    path += gap
                # The diffracted ray leaves at the angle of incidence, on the other side of the grating's normal.
                return path + along(minus(contact, second), turned(apex - wedge + incidence))

            colours = [2 * mp.pi * gs.LIGHT / mp.mpf(v) for v in ends]
            tip = (separation, separation * mp.tan(max(trace(x) for x in colours)))
            reach = max(trace(x, tip) for x in colours) if detached else 0
            contact = (tip[0] + reach * mp.sin(apex), tip[1] - reach * mp.cos(apex))
            for wavelength in (1005e-9, 1030e-9, 1055e-9):
                x = 2 * mp.pi * gs.LIGHT / mp.mpf(wavelength)
                self.assertLess(abs(derivative(phase, x) / (trace(x, tip, contact) / gs.LIGHT) - 1), 1e-20)

    def test_pulses(self):
        """Energies, spectra, widths and autocorrelation against plain quadrature."""
        shapes = (
            (lambda t: math.exp(-(t**2) / 2), gs.gaussian_peak_power, gs.FWHM_GAUSSIAN, lambda w: gs.gaussian_spectrum(w, 1, 1), gs.GAUSSIAN_PRODUCT),
            (lambda t: 1 / math.cosh(min(t, 300)), gs.sech_peak_power, gs.FWHM_SECH, lambda w: gs.sech_spectrum(w, 1, 1), gs.SECH_PRODUCT),
            (lambda t: 1 / (1 + t * t), gs.lorentzian_peak_power, 2 * math.sqrt(math.sqrt(2) - 1), lambda w: gs.lorentzian_spectrum(w, 1, 1), gs.LORENTZIAN_PRODUCT),
        )
        for field, peak, fwhm, spectrum, product in shapes:
            energy = 2 * quad(lambda t: field(t) ** 2, 0, np.inf, epsabs=1e-13)[0]
            self.assertAlmostEqual(peak(energy, fwhm), 1, 10)
            self.assertAlmostEqual(field(fwhm / 2) ** 2, 0.5, 12)
            for w in (0.3, 1.7):
                self.assertAlmostEqual(2 * quad(field, 0, np.inf, weight="cos", wvar=w)[0], spectrum(w), 7)
            half = np.pi * product / fwhm
            self.assertAlmostEqual((spectrum(half) / spectrum(1e-12)) ** 2, 0.5, 9)
        for m in (1, 2, 5):
            field = lambda t: math.exp(-(t ** (2 * m)) / 2)
            energy = 2 * quad(lambda t: field(t) ** 2, 0, 9, epsabs=1e-13, points=[1])[0]
            second = 2 * quad(lambda t: t * t * field(t) ** 2, 0, 9, epsabs=1e-13, points=[1])[0]
            self.assertAlmostEqual(gs.supergaussian_energy(1, 1, m), energy, 11)
            self.assertAlmostEqual(gs.supergaussian_rms(1, m), math.sqrt(second / energy), 11)
            self.assertAlmostEqual(field(gs.supergaussian_fwhm(1, m) / 2) ** 2, 0.5, 12)
            for w in (0.4, 6.0):
                self.assertAlmostEqual(gs.supergaussian_spectrum(w, 1, m), 2 * quad(lambda t: field(t) * math.cos(w * t), 0, 9, epsabs=1e-13, limit=400, points=[1])[0], 10)
        overlap = quad(lambda t: 1 / (math.cosh(t) * math.cosh(t - 1.2)) ** 2, -40, 40, epsabs=1e-13, points=[0, 1.2])[0]
        self.assertAlmostEqual(gs.sech_autocorrelation(1.2), overlap / (4 / 3), 10)

    def test_filters(self):
        t0, tau, corner = 1.3, 0.9, 1.1
        inside = lambda w, chirp=0, offset=0: math.exp(-((w - offset) ** 2) * t0**2 / (1 + chirp**2) - w * w * tau * tau)
        for chirp, offset in ((0, 0), (2, 0), (2, 0.7)):
            kept = quad(inside, -40, 40, (chirp, offset), points=[0])[0] / (math.sqrt(math.pi * (1 + chirp**2)) / t0)
            self.assertAlmostEqual(gs.filtered_energy_fraction(t0, tau, chirp, offset), kept, 11)
            if not offset:
                out = quad(lambda t: abs(gs.gaussian_filtered(t, t0, 1.0, tau, chirp)) ** 2, -40, 40, points=[0])[0]
                self.assertAlmostEqual(out / (t0 * math.sqrt(math.pi)), kept, 10)
        kept = quad(lambda w: math.exp(-((w * t0) ** 2) - (w / corner) ** 4), -9, 9)[0] * t0 / math.sqrt(math.pi)
        self.assertAlmostEqual(gs.second_order_filter_energy(t0, corner), kept, 11)
        self.assertAlmostEqual(math.exp(-((math.pi * 0.25 * gs.filter_time(0.25)) ** 2)), 0.5, 12)

    def test_best_compression(self):
        """The best GDD is a true minimum of the width factor of [P] p. 86, and conversions undo each other."""
        for chirp in (2, -3):
            factor = lambda x: cs.width_factor(x, chirp)
            best = mp.mpf(gs.best_gdd(1.0, chirp))
            self.assertLess(abs(derivative(factor, best)), 1e-12)
            self.assertAlmostEqual(float(factor(best)), gs.shortest(1.0, chirp), 12)
        for wavelength, d, slope in ((1550e-9, 17e-6, 58.0), (1310e-9, -2e-6, 90.0)):
            beta2, beta3 = gs.beta2_from_d(d, wavelength), gs.beta3_from_d(d, slope, wavelength)
            self.assertAlmostEqual(gs.d_from_beta2(beta2, wavelength) / d, 1, 12)
            self.assertAlmostEqual(gs.slope_from_betas(beta2, beta3, wavelength) / slope, 1, 11)


# ------------------------------------------------------------------ the ports against the formulas
class Ports(unittest.TestCase):
    def agree(self, found, exact, tolerance, *wrong):
        """Within ``tolerance`` of the exact value, and at least five tolerances away from every wrong one."""
        self.assertLessEqual(deviation(found, exact), tolerance)
        for other in wrong:
            self.assertGreater(deviation(found, other), 5 * tolerance)


class PulsesAtTheTransformLimit(Ports):
    """Peak power 2 W, 1 ps at half maximum.  Smooth pulses on this grid: only rounding is left."""

    def test_gaussian(self):
        t0, exact = 1 / gs.FWHM_GAUSSIAN, None
        exact = cs.gaussian(T, t0, 2.0)
        energy = 2.0 / gs.gaussian_peak_power(1, 1.0)  # pJ
        fields = {
            "laserfun": Pulse("gaussian", CENTRE, 1.0, WINDOW, power=2.0, npts=N).at,
            "gnlse": envelopes.GaussianEnvelope(2.0, 1.0).A(T),
            "pyofss": Gaussian(width=1.0, peak_power=2.0, using_fwhm=True).generate(T + WINDOW / 2),
            "Cornell": np.ravel(cornell.build_MMgaussian(1.0, WINDOW, energy * 1e-3, 1, N)["fields"]),
        }
        for name, field in fields.items():
            with self.subTest(port=name):
                self.agree(field, exact, 1e-13, cs.gaussian(T, 1.01 * t0, 2.0))
                self.assertAlmostEqual(np.sum(abs(field) ** 2) * DT / energy, 1, 12)
                spectrum = abs(to_spectrum(field)) * WINDOW
                self.agree(spectrum, gs.gaussian_spectrum(W, t0, 2.0), 1e-13, gs.sech_spectrum(W, t0, 2.0))

    def test_sech_and_lorentzian(self):
        t0 = 1 / gs.FWHM_SECH
        exact = math.sqrt(2) / np.cosh(T / t0)
        fields = {
            "laserfun": Pulse("sech", CENTRE, 1.0, WINDOW, power=2.0, npts=N).at,
            "gnlse": envelopes.SechEnvelope(2.0, 1.0).A(T),
            "pyofss": Sech(width=1.0, peak_power=2.0, using_fwhm=True).generate(T + WINDOW / 2),
        }
        for name, field in fields.items():
            with self.subTest(port=name):
                self.agree(field, exact, 1e-13, math.sqrt(2) / np.cosh(1.01 * T / t0))
                self.agree(abs(to_spectrum(field)) * WINDOW, gs.sech_spectrum(W, t0, 2.0), 1e-12, gs.gaussian_spectrum(W, t0, 2.0))
                self.assertAlmostEqual(np.sum(abs(field) ** 2) * DT * gs.sech_peak_power(1, 1.0), 2, 12)
        tau = 1 / (2 * math.sqrt(math.sqrt(2) - 1))
        field = envelopes.LorentzianEnvelope(2.0, 1.0).A(T)
        # Tails cut at +-20 ps: 2 tau/(pi 20 ps) = 2.5 % of the spectrum is missing at most.
        self.agree(abs(to_spectrum(field)) * WINDOW, gs.lorentzian_spectrum(W, tau, 2.0), 2 * tau / (math.pi * WINDOW / 2), gs.lorentzian_spectrum(W, 1.5 * tau, 2.0))

    def test_time_bandwidth_products(self):
        """0.441 and 0.315 measured on the ports; straight lines between samples cost under 1e-3."""
        for shape, product in (("gaussian", gs.GAUSSIAN_PRODUCT), ("sech", gs.SECH_PRODUCT)):
            pulse = Pulse(shape, CENTRE, 1.0, WINDOW, npts=N)
            measured = pulse.calc_width() * width(W / (2 * np.pi), abs(pulse.aw) ** 2)
            self.assertLess(abs(measured / product - 1), 2e-3)
            self.assertGreater(abs(measured / product - 1.01), 5e-3)
        duration, bandwidth = cornell.calc_duration_bandwidth(T[:, None], W[:, None] / (2 * np.pi), cs.gaussian(T, 1 / gs.FWHM_GAUSSIAN, 1.0)[:, None], "frequency")
        # Cornell drops everything under 1/50 before taking the rms width: exact loss for a Gaussian.
        x = math.sqrt(math.log(50))
        cut = math.sqrt(1 - 2 * x * math.exp(-x * x) / (math.sqrt(math.pi) * math.erf(x)))
        self.assertLess(abs(float(np.ravel(duration)[0]) - cut), 2e-3)
        self.assertLess(abs(float(np.ravel(bandwidth)[0]) / gs.GAUSSIAN_PRODUCT - cut), 2e-2)  # 23 lines only across the spectrum

    def test_average_power(self):
        """laserfun with 10 mW at 100 MHz, 0.2 ps: 100 pJ, hence 440.7 W of peak power for a sech."""
        pulse = Pulse("sech", CENTRE, 0.2, WINDOW, power=0.01, npts=N, power_is_avg=True, frep_MHz=100)
        self.assertAlmostEqual(pulse.epp / 1e-10, 1, 10)
        self.assertAlmostEqual(np.max(pulse.it) / gs.sech_peak_power(1e-10, 0.2e-12), 1, 10)
        self.assertGreater(abs(np.max(pulse.it) / gs.gaussian_peak_power(1e-10, 0.2e-12) - 1), 0.05)

    def test_supergaussian(self):
        """[P] p. 70 for m = 1, 2 and 5: width, energy, rms width and spectrum."""
        for m in (1, 2, 5):
            pulse = Gaussian(width=1.0, peak_power=1.0, m=m, using_fwhm=True)
            t0 = 1.0 / gs.supergaussian_fwhm(1, m)
            field = pulse.generate(T + WINDOW / 2)
            power = abs(field) ** 2
            self.assertAlmostEqual(pulse.width / t0, 1, 13)
            self.assertAlmostEqual(np.sum(power) * DT / gs.supergaussian_energy(1, t0, m), 1, 11)
            self.assertAlmostEqual(math.sqrt(np.sum(T**2 * power) / np.sum(power)) / gs.supergaussian_rms(t0, m), 1, 11)
            self.assertGreater(abs(gs.supergaussian_energy(1, t0, m) / gs.supergaussian_energy(1, t0, m + 1) - 1), 1e-3)
            some = np.arange(N // 2, N // 2 + 200, 20)
            exact = np.array([gs.supergaussian_spectrum(w, t0, m) for w in W[some]])
            self.agree((to_spectrum(field) * WINDOW)[some], exact, 1e-11, 1.01 * exact)

    def test_two_supergaussians_are_too_wide(self):
        """Not among the known differences: the half-maximum width is only right for m = 1."""
        for m in (2, 5):
            field = cornell.build_MMgaussian(1.0, WINDOW, 1e-3, 1, N, ("ifft", 0), 1, 0, m)["fields"]
            power = abs(np.ravel(field)) ** 2
            ratio = math.log(2) ** (1 / (2 * m) - 0.5)  # 1.096 and 1.158
            self.assertLess(abs(width(T, power) / ratio - 1), 1e-3)
            self.assertAlmostEqual(np.sum(power) * DT, gs.supergaussian_energy(1, 1, m) / math.sqrt(math.pi), 9)  # 1 pJ asked
            spectral = cornell.build_MMspectralGaussian(1.0, WINDOW, 1e-3, 1, N, ("ifft", 0), 1, 0, m)["fields"]
            self.assertLess(abs(width(W / (2 * np.pi), abs(to_spectrum(spectral)) ** 2) / ratio - 1), 1e-2)  # 40 lines across
        for order in (4, 6):
            grid, pulse = plp_setup(order=order)
            ratio = 2 * 4 ** (-1 / order)  # 1.414 and 1.587
            self.assertLess(abs(width(grid.time_window, abs(pulse.field[0]) ** 2) / 1e-12 / ratio - 1), 1e-3)

    def test_rounded_sech_of_pylaserpulse(self):
        """1.76 is written for 1.7627: the pulse is 0.16 % too long."""
        grid, pulse = plp_setup(shape="sech")
        x = grid.time_window * 1e12
        self.agree(pulse.field[0], 1 / np.cosh(1.76 * x), plp_noise(grid), 1 / np.cosh(gs.FWHM_SECH * x))

    def test_limit_of_a_chirped_pulse(self):
        """C = 3: the shortest pulse of the same spectrum is sqrt(10) times shorter and sqrt(10) times stronger."""
        t0 = 1 / gs.FWHM_GAUSSIAN
        start = np.conj(cs.gaussian(T, t0, 1.0, 3))
        limit = cs.gaussian(T, gs.shortest(t0, 3), math.sqrt(10))
        wrong = cs.gaussian(T, t0 / 3, 3.0)
        pulse = Pulse("gaussian", CENTRE, 1.0, WINDOW, npts=N)
        pulse.at = start
        self.agree(pulse.transform_limit().at, limit, 1e-12, wrong)
        self.agree(np.ravel(calc_transform_limited(start[:, None])), limit, 1e-12, wrong)
        # Not among the known differences, and small: remove_betans gives the limit back one sample too late.
        late = abs(np.ravel(remove_betans(start[:, None], 2, 3)))
        self.assertGreater(deviation(late, limit), 0.01)
        self.agree(np.roll(late, -1), limit, 1e-9, wrong)
        grid, other = plp_setup(chirp=3)
        x = grid.time_window * 1e12
        # Its noise, once stripped of its phase, adds up at t = 0: rms value times the root of the number of lines.
        together = plp_noise(grid) / 5 * math.sqrt(len(grid.sim_idx))
        self.agree(other.transform_limit, 2 * cs.gaussian(x, gs.shortest(t0, 3), math.sqrt(10)) ** 2, 2 * together / 10**0.25, 2 * cs.gaussian(x, t0 / 3, 3.0) ** 2)

    def test_autocorrelation(self):
        """[J] p. 103: factors 1.414 (Gaussian) and 1.54 (sech) between the autocorrelation and the pulse."""
        for shape, factor in (("Gauss", math.sqrt(2)), ("sech", 1.5427)):
            grid, pulse = plp_setup(shape=shape)
            pulse.get_autocorrelation(pulse.field, 1.0)
            ratio = width(grid.time_window, pulse.autocorrelation) / width(grid.time_window, abs(pulse.field[0]) ** 2)
            self.assertLess(abs(ratio / factor - 1), 1e-3)
            self.assertGreater(abs(ratio / (1.4142 + 1.5427 - factor) - 1), 0.05)


class QuadraticPhaseOnAChirpedPulse(Ports):
    """[P] p. 85 and 86: the pulse shortens if C beta2 < 0, down to a known place."""

    def test_best_place(self):
        for chirp in (2, -2):
            best = gs.best_gdd(1 / gs.FWHM_GAUSSIAN, chirp)
            for gdd in (best, 3 * best, -best):
                t0, axes, found, noise = chirped_outputs(gdd, chirp)
                for name, field in found.items():
                    t = axes.get(name, T)
                    exact = cs.gaussian_dispersed(t, t0, 1.0, gdd, 1.0, chirp)
                    with self.subTest(port=name, chirp=chirp, gdd=gdd):
                        self.agree(field, exact, noise / np.max(abs(exact)) if name == "pyLaserPulse" else 1e-12, cs.gaussian_dispersed(t, t0, 1.0, -gdd, 1.0, chirp), cs.gaussian_dispersed(t, t0, 1.0, 1.01 * gdd, 1.0, chirp))
                        if gdd == best:
                            self.assertAlmostEqual(np.max(abs(field) ** 2) / math.sqrt(1 + chirp**2), 1, 6)

    def test_dispersion_list_is_modified(self):
        """Not among the known differences: pyLaserPulse writes two zeros into the caller's list, so a second component differs."""
        grid, _ = plp_setup()
        betas, seen = [2e-25], []
        for _ in range(2):
            seen.append(np.fft.fftshift(plp_component(grid, betas=betas).dispersion[0]).imag)
        self.agree(seen[0], 2e-25 * grid.omega**2 / 2, 1e-12)
        self.assertEqual(betas, [0, 0, 0, 0, 2e-25])
        self.agree(seen[1], 2e-25 * grid.omega**4 / 24, 1e-12)

    def test_third_order(self):
        """An unchirped Gaussian under a cubic phase: Airy function, tail after the pulse if positive ([P] p. 90)."""
        t0, axes, found, noise = chirped_outputs(0.0, 0, 0.3)
        for name, field in found.items():
            t = axes.get(name, T)
            inside = abs(t) < 8
            exact = lambda b: cs.gaussian_third_order(t[inside], t0, 1.0, b, 1.0)
            with self.subTest(port=name):
                self.agree(field[inside], exact(0.3), noise / np.max(abs(exact(0.3))) if name == "pyLaserPulse" else 1e-9, exact(-0.3), exact(0.303))

    def test_chirp_that_gives_a_wanted_duration(self):
        """Cornell calc_chirp: 1 ps stretched to 5 ps, both signs; the exact GDD is +-T0 sqrt(T1^2 - T0^2)."""
        t0 = 1 / gs.FWHM_GAUSSIAN
        start = cs.gaussian(T, t0, 1.0)
        offset = np.fft.ifftshift(W)[:, None]
        for sign in (1, -1):
            chirp, field = calc_chirp()["Gaussian"](5.0, offset, np.fft.ifft(np.fft.ifftshift(start))[:, None], sign)
            exact = sign * gs.stretching_gdd(t0, 5 * t0)
            self.agree(float(chirp[0, 0]), exact, 1e-10, 5 * sign * t0**2)
            # A GDD known to 1e-10 turns the edges of the spectrum, 20 rad away, by some 1e-9.
            self.agree(np.fft.fftshift(np.ravel(field)), np.conj(cs.gaussian_dispersed(T, t0, 1.0, exact, 1.0)), 2e-9, np.conj(cs.gaussian_dispersed(T, t0, 1.0, -exact, 1.0)))

    def test_phase_read_back(self):
        """Cornell characterize_spectral_phase on a known phase: 0.4 ps^2 and 0.02 ps^3."""
        t0 = 0.3 / gs.FWHM_GAUSSIAN
        spectrum = gs.gaussian_spectrum(W, t0, 1.0) * np.exp(1j * (0.4 / 2 * W**2 / 10 + 0.002 / 6 * W**3))
        field = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(spectrum)))
        second, third, *_ = characterize_spectral_phase((W / (2 * np.pi))[:, None], field[:, None], 3)
        self.assertAlmostEqual(second.item() / 0.04e6, 1, 6)
        self.assertAlmostEqual(third.item() / 0.002e9, 1, 5)


class GratingPair(Ports):
    def test_dispersion_along_the_spectrum(self):
        """Double pass, all orders at once.  The second difference over 0.63 rad/ps leaves (0.63^2/12) phi4/phi2 = 4e-7."""
        wavelength, found = grating_curves()
        exact = lambda gap=GAP, incidence=INCIDENCE: 2 * gs.grating_gdd(wavelength * 1e-9, gap, PERIOD, incidence) * 1e24
        self.assertGreater(np.ptp(wavelength), 60)
        self.assertGreater(np.ptp(exact()) / abs(np.mean(exact())), 0.3)  # third order really is at stake
        for name in ("Cornell, réflexion", "Cornell, transmission", "laserfun"):
            with self.subTest(port=name):
                self.agree(found[name], exact(), 1e-6, exact() / 2, -exact(), exact(incidence=1.01 * INCIDENCE), exact(1.01 * GAP))
        centre = 2 * gs.grating_gdd(CENTRE * 1e-9, GAP, PERIOD, INCIDENCE) * 1e24
        self.agree(found["Cornell, ordre 2 seul"], np.full(wavelength.size, centre), 1e-6, exact())

    def test_numbers_announced_by_laserfun(self):
        device = laserfun.TreacyCompressor(1000, incident_angle_degrees=35)
        self.assertAlmostEqual(math.sin(laserfun.TreacyCompressor(1000, littrow_wavelength_nm=CENTRE).g) / 0.515, 1, 12)
        phase = lambda w: 2 * gs.grating_phase(w, mp.mpf(GAP), mp.mpf(PERIOD), mp.mpf(INCIDENCE))
        for wavelength in (1000.0, 1030.0, 1064.0):
            w = 2 * mp.pi * gs.LIGHT / (mp.mpf(wavelength) * mp.mpf("1e-9"))
            second, third, fourth = device.calc_dispersion(wavelength, GAP)
            for found, order, tolerance in ((second, 2, 1e-9), (third, 3, 1e-7), (fourth, 4, 1e-4)):  # finite differences, step 1e-5 w
                exact = float(derivative(phase, w, order)) * 1e12**order
                self.agree(found, exact, tolerance, 1.01 * exact, exact / 2)
            self.agree(second, 2 * gs.grating_gdd(wavelength * 1e-9, GAP, PERIOD, INCIDENCE) * 1e24, 1e-9)
            self.agree(third, 2 * gs.grating_tod(wavelength * 1e-9, GAP, PERIOD, INCIDENCE) * 1e36, 1e-7)
            delay = device.calc_dphi_domega(float(w), GAP)
            self.agree(delay, float(gs.grating_group_delay(w, mp.mpf(GAP), mp.mpf(PERIOD), mp.mpf(INCIDENCE))), 1e-9)
        step = (device.calc_theta(1031.0) - device.calc_theta(1029.0)) / 2e-9
        self.agree(-step, gs.angular_dispersion(1030e-9, PERIOD, INCIDENCE), 1e-5, 1 / PERIOD)  # [W] p. 45

    def test_glass_then_gratings(self):
        """200 fs through 20 cm of N-SF10, then the gratings that cancel its GDD: only third order is left.

        Exact duration by [J] A.31, whatever the phase: the variance of the group delay adds to that of the pulse.
        """
        t0, wavelength = 0.2 / gs.FWHM_GAUSSIAN, CENTRE * 1e-9
        gdd, tod = 0.2 * gs.glass_beta2(wavelength, gs.SF10) * 1e24, 0.2 * gs.glass_beta3(wavelength, gs.SF10) * 1e36
        gap = -gdd / (2 * gs.grating_gdd(wavelength, 1.0, PERIOD, INCIDENCE) * 1e24)
        pulse = Pulse("gaussian", CENTRE, 0.2, WINDOW, npts=N, GDD=gdd, TOD=tod)
        stretched = np.sqrt(np.sum(T**2 * pulse.it) / np.sum(pulse.it))
        laserfun.TreacyCompressor(1000, incident_angle_degrees=35).apply_phase_to_pulse(gap, pulse)
        weight = np.exp(-((W * t0) ** 2))
        frequency = (W + 2 * np.pi * C / CENTRE) * 1e12
        inside = weight > 1e-30
        def rms(gap):
            delay = gdd * W[inside] + tod * W[inside] ** 2 / 2 + 2e12 * gs.grating_group_delay(frequency[inside], gap, PERIOD, INCIDENCE)
            mean = np.average(delay, weights=weight[inside])
            return math.sqrt(t0**2 / 2 + np.average((delay - mean) ** 2, weights=weight[inside]))
        mean = np.sum(T * pulse.it) / np.sum(pulse.it)
        found = math.sqrt(np.sum((T - mean) ** 2 * pulse.it) / np.sum(pulse.it))
        self.agree(found, rms(gap), 1e-6, rms(0.99 * gap), rms(2 * gap), t0 / math.sqrt(2))
        self.assertGreater(stretched / found, 1.5)

    def test_search_of_the_best_distance(self):
        """Cornell looks for the highest peak; with a purely quadratic pair the best distance is known exactly."""
        t0, chirp = 1 / gs.FWHM_GAUSSIAN, 4
        start = np.conj(cs.gaussian(T, t0, 1.0, chirp))
        per_metre = 2 * gs.grating_gdd(CENTRE * 1e-9, 1.0, PERIOD, INCIDENCE) * 1e24
        exact = gs.best_gdd(t0, chirp) / per_metre
        def widths(values, positions, **_):
            return np.array([width(np.ravel(positions), np.ravel(values))])
        with np.errstate(all="ignore"):
            distance, duration, field, *_ = quiet(pulse_compressor, "Treacy-beta2", INCIDENCE, CENTRE, T, start[:, None], PERIOD, findpeaks=widths)
        # The search stops when the peak moves by less than 1e-4: within 1.5 % of the place for this pulse.
        self.agree(float(np.ravel(distance)[0]), exact, 0.015, 2 * exact)
        self.assertLess(abs(np.max(abs(field) ** 2) / math.sqrt(1 + chirp**2) - 1), 1e-3)
        self.assertLess(abs(float(np.ravel(duration)[0]) / 1e3 / gs.shortest(1.0, chirp) - 1), 1e-3)
        at_place = pulse_compressor_single("Treacy-beta2", exact, INCIDENCE, CENTRE, T, start[:, None], PERIOD)
        # Cornell cuts the spectrum under 1e-3 of its largest amplitude: the field changes by erfc(sqrt(ln 1000)) = 2e-4.
        self.agree(abs(np.ravel(at_place)), cs.gaussian(T, gs.shortest(t0, chirp), math.sqrt(1 + chirp**2)), 1e-3, cs.gaussian(T, t0 / chirp, chirp))

    def test_stretchers(self):
        """The two-mirror Offner undoes a grating pair exactly; the lens pair at its centre.  Announced sign: OPT-22."""
        start = np.exp(-(T**2) / (2 * SHORT**2))[:, None]
        kept = np.flatnonzero(gs.gaussian_spectrum(W, SHORT, 1.0)[4:-4] > 5e-3 * gs.gaussian_spectrum(0, SHORT, 1.0))
        wavelength = 2 * np.pi * C / (W[4:-4][kept] + 2 * np.pi * C / CENTRE) * 1e-9
        pair = 2 * gs.grating_gdd(wavelength, GAP, PERIOD, INCIDENCE) * 1e24
        # recover_info[1] is the conjugate of the phase factor that was applied
        applied = lambda out: curvature(1.0 + 0 * W, np.conj(np.ravel(out[-1][1])), 4)[kept]
        out = pulse_stretcher_addNormalDispersion_single("double-Offner", GAP, INCIDENCE, CENTRE, T, start, PERIOD, 0.5)
        self.agree(applied(out), -pair, 1e-6, pair, -pair / 2)
        out = pulse_stretcher_addAnomalousDispersion_single("Treacy-t", GAP, INCIDENCE, CENTRE, T, start, PERIOD)
        self.agree(applied(out), pair, 1e-6, -pair, pair / 2)
        announced = float(np.ravel(out[1])[0]) * 1e-6  # fs^2
        self.agree(announced, -2 * gs.grating_gdd(CENTRE * 1e-9, GAP, PERIOD, INCIDENCE) * 1e24, 1e-6)
        focal, away = 0.1, 1e-3
        cosine = math.cos(gs.diffraction_angle(CENTRE * 1e-9, PERIOD, INCIDENCE))
        exact = 2 * gs.grating_gdd(CENTRE * 1e-9, 2 * away * cosine, PERIOD, INCIDENCE) * 1e24
        k = kept.size // 2
        out = pulse_stretcher_addAnomalousDispersion_single("Martinez", focal + away, INCIDENCE, CENTRE, T, start, PERIOD, focal, False, -1)
        self.agree(applied(out)[k], exact, 1e-3, -exact, exact / 2)
        out = pulse_stretcher_addNormalDispersion_single("Martinez", focal - away, INCIDENCE, CENTRE, T, start, PERIOD, focal)
        self.agree(applied(out)[k], -exact, 1e-3, exact, -exact / 2)

    def test_pylaserpulse(self):
        """Already known, OPT-17: twice too much once applied.  Not in that finding: the announced curve is right at
        its centre only, one of the three cosines being frozen there, so 12 % of the third order is missing."""
        wavelength, announced, applied = grating_compressor_plp(GAP)
        exact = 2 * gs.grating_gdd(wavelength, GAP, PERIOD, INCIDENCE) * 1e24
        k = wavelength.size // 2
        self.assertAlmostEqual(announced[k] / exact[k], 1, 9)
        self.assertAlmostEqual(applied[k] / exact[k], 2, 4)
        slope = lambda curve: np.gradient(curve, 2 * np.pi * C / (wavelength * 1e9))[k]
        third = 2 * gs.grating_tod(CENTRE * 1e-9, GAP, PERIOD, INCIDENCE) * 1e36
        self.assertAlmostEqual(slope(exact) / third, 1, 5)
        self.assertAlmostEqual(slope(applied) / third, 5.25, 2)
        cosines = np.cos(gs.diffraction_angle(wavelength, PERIOD, INCIDENCE)) / math.cos(gs.diffraction_angle(CENTRE * 1e-9, PERIOD, INCIDENCE))
        self.assertLess(deviation(announced, exact * cosines), 1e-9)
        self.assertAlmostEqual(slope(announced) / third, 0.876, 3)


class PrismPair(Ports):
    def test_dispersion_along_the_spectrum(self):
        """The rays are traced glass by glass in Cornell; the exact phase is (w/c) l cos(beta), all orders."""
        w, found, setting = prism_curve()
        some = np.linspace(0, w.size - 1, 25).astype(int)
        exact = exact_prism_curve(w[some], setting)
        self.assertTrue(np.all(exact < 0))
        self.assertGreater(np.ptp(exact) / abs(exact.mean()), 0.3)
        turned = exact_prism_curve(w[some], (*setting[:4], setting[4] + math.radians(0.5)))
        # A phase of 5e6 rad is known to 1e-9 rad: 1e-6 is left on its curvature.
        self.agree(found[some], exact, 1e-5, exact / 2, -exact, 1.01 * exact, turned)


class GrismPair(Ports):
    """600 lines/mm on silica prisms, 5 cm apart, order -1, double pass, exact at all orders."""

    def curves(self, kind, angle, detached):
        w, found, ends = grism_curve(kind, math.radians(angle), math.radians(angle))
        return found, exact_grism_curve(w, ends, math.radians(angle), math.radians(angle), detached)

    def test_grating_ruled_on_the_prism(self):
        found, exact = self.curves("grism1", 20, False)
        self.assertTrue(np.all(exact < 0))
        # Second difference over 1.26 rad/ps: (1.26^2/12) phi4/phi2 is below 2e-6.
        self.agree(found, exact, 2e-6, -exact, exact / 2, 1.01 * exact)

    def test_detached_grating_has_the_wrong_sign(self):
        """Not among the known differences.  The groove term of the second grating is added instead of subtracted."""
        found, exact = self.curves("grism2", 40, True)
        self.assertTrue(np.all(exact < 0))
        self.assertTrue(np.all(found > 0))
        middle = exact.size // 2
        self.assertLess(abs(found[middle] / exact[middle] + 0.405), 0.01)


class BulkGlass(Ports):
    WAVELENGTHS = np.linspace(600e-9, 1700e-9, 23)

    def test_index(self):
        for name, glass in GLASSES.items():
            a, b = cornell.Sellmeier_coefficients(name)
            u = (self.WAVELENGTHS[:, None] * 1e6) ** 2
            self.agree(np.sqrt(1 + np.sum(a * u / (u - b**2), axis=1)), gs.refractive_index(self.WAVELENGTHS, glass), 1e-14, gs.refractive_index(1.01 * self.WAVELENGTHS, glass))
        with tempfile.TemporaryDirectory() as folder:
            table = Path(folder) / "silica.dat"
            table.write_text("B C\n" + "".join(f"{b!r} {math.sqrt(c)!r}\n" for b, c in zip(*gs.SILICA)))
            found = plp_utils.Sellmeier(self.WAVELENGTHS, table)
        self.agree(found, gs.refractive_index(self.WAVELENGTHS, gs.SILICA), 1e-14)

    def test_dispersion(self):
        """Cornell's centred differences of beta: their error is dw^2/12 beta4, below 1e-4 for 1 THz steps."""
        for name, centre in (("silica", 1.55e-6), ("BK7", 0.8e-6), ("N-SF10", 0.8e-6), ("sapphire", 0.8e-6)):
            glass, span, count = GLASSES[name], 20.0, 41
            frequency = 2.99792458e-4 / centre + np.linspace(-span / 2, span / 2, count)
            a, b = cornell.Sellmeier_coefficients(name)
            u = (299.792458 / frequency[:, None]) ** 2
            index = np.sqrt(1 + np.sum(a * u / (u - b**2), axis=1))
            curves = beta_derivatives(index[:, None], centre, span, 3)
            for order, exact, tolerance in ((2, gs.glass_beta2, 1e-4), (3, gs.glass_beta3, 1e-3)):
                x = np.ravel(curves["wavelength_full"][order]) * 1e-6
                found = np.ravel(curves["beta_full"][order])  # fs^n/mm
                wanted = exact(x, glass) * 1e15**order * 1e-3
                with self.subTest(glass=name, order=order):
                    self.agree(found, wanted, tolerance, 1.01 * wanted, -wanted)

    def test_gases_do_not_follow_the_same_formula(self):
        """Not a difference: the table keeps n^2 - 1 for some gases and n - 1 for others, and says which beside each one."""
        a, b = cornell.Sellmeier_coefficients("air")
        total = float(np.sum(a * 0.5**2 / (0.5**2 - b**2)))
        published = 0.05792105 / (238.0185 - 4) + 0.00167917 / (57.362 - 4)  # Ciddor 1996, n - 1 at 0.5 um
        self.assertAlmostEqual(total / published, 1, 12)
        self.assertAlmostEqual((math.sqrt(1 + total) - 1) / published, 0.5, 3)


class OpticalFilters(Ports):
    def pyofss_filter(self, m, bandwidth, repeats=1, start=None):
        domain = Domain(1, N, WINDOW, 193.1)
        field = np.exp(-(T**2) / (2 * (1 / gs.FWHM_GAUSSIAN) ** 2)).astype(complex) if start is None else start
        for _ in range(repeats):
            field = Filter(width_nu=bandwidth, m=m, using_fwhm=True)(domain, field)
        return field

    def test_gaussian_pulse_through_a_gaussian_filter(self):
        """1 ps through 0.3 THz: 1.79 ps, 56 % of the energy; chirped with C = 2, 29 %."""
        t0, bandwidth = 1 / gs.FWHM_GAUSSIAN, 0.3
        tau = gs.filter_time(bandwidth)
        for chirp in (0, 2):
            start = np.conj(cs.gaussian(T, t0, 1.0, chirp)).astype(complex)
            exact = lambda x: np.conj(gs.gaussian_filtered(T, t0, 1.0, x, chirp))
            nanometres = bandwidth * CENTRE**2 / C
            edges = C / (CENTRE - nanometres / 2) - C / (CENTRE + nanometres / 2)
            out = cornell.gaussian_spectral_filter({"fields": start[:, None], "dt": DT}, C / CENTRE, CENTRE, nanometres * bandwidth / edges)[0]
            for name, field, tolerance in (("pyofss", self.pyofss_filter(1, bandwidth, start=start), 1e-12), ("Cornell", np.ravel(out["fields"]), 1e-7)):
                with self.subTest(port=name, chirp=chirp):
                    self.agree(field, exact(tau), tolerance, exact(1.01 * tau), exact(math.sqrt(2) * tau))
                    kept = np.sum(abs(field) ** 2) / np.sum(abs(start) ** 2)
                    self.assertAlmostEqual(kept / gs.filtered_energy_fraction(t0, tau, chirp), 1, 6)
            both = np.sum(abs(out["fields"]) ** 2 + abs(out["rejected_fields"]) ** 2)
            self.assertAlmostEqual(both / np.sum(abs(start) ** 2), 1, 12)

    def test_offset_and_second_order(self):
        t0, tau = 1 / gs.FWHM_GAUSSIAN, gs.filter_time(0.3)
        start = np.exp(-(T**2) / (2 * t0**2)) * np.exp(-2j * np.pi * 0.2 * T)  # 0.2 THz above the filter, exp(-i w t)
        kept = np.sum(abs(self.pyofss_filter(1, 0.3, start=start)) ** 2) / np.sum(abs(start) ** 2)
        self.assertAlmostEqual(kept / gs.filtered_energy_fraction(t0, tau, 0, 2 * np.pi * 0.2), 1, 10)
        self.assertGreater(gs.filtered_energy_fraction(t0, tau) / kept, 1.3)
        start = np.exp(-(T**2) / (2 * t0**2)).astype(complex)
        kept = np.sum(abs(self.pyofss_filter(2, 0.3)) ** 2) / np.sum(abs(start) ** 2)
        corner = np.pi * 0.3 / math.log(2) ** 0.25
        self.assertAlmostEqual(kept / gs.second_order_filter_energy(t0, corner), 1, 10)
        self.assertGreater(abs(kept / gs.second_order_filter_energy(t0, 1.01 * corner) - 1), 1e-3)

    def test_cascade(self):
        """[W] p. 65: ten filters leave 32 % of the band for m = 1, 56 % for m = 2, 89 % for m = 10."""
        flat = np.zeros(N, complex)
        flat[N // 2] = 1.0
        for m in (1, 2, 10):
            for number in (1, 2, 5, 10):
                power = abs(to_spectrum(self.pyofss_filter(m, 20.0, number, flat))) ** 2
                found = width(W / (2 * np.pi), power) / 20.0
                self.assertLess(abs(found / gs.cascade_narrowing(number, m) - 1), 1e-4)  # 0.025 THz between samples
                if number > 1:
                    self.assertGreater(abs(found / number ** (-1 / m) - 1), 5e-3)

    def test_bandwidth_of_a_pylaserpulse_component(self):
        """Its "bandwidth" is the full width at 1/e of the power, hence 0.912 of it at half maximum (order 2)."""
        grid, _ = plp_setup()
        component = plp_component(grid, 20e-9)
        power = np.fft.fftshift(component.transmission_spectrum[0])
        self.assertLess(abs(width(grid.lambda_window[::-1], power[::-1]) / 20e-9 / math.log(2) ** 0.25 - 1), 1e-3)
        self.assertLess(abs(width(grid.lambda_window[::-1], power[::-1], math.exp(-1)) / 20e-9 - 1), 1e-3)

    def cornell_spectra(self, function, *arguments):
        start = np.exp(-(T**2) / (2 * SHORT**2))
        out = function({"fields": start[:, None], "dt": DT}, C / CENTRE, *arguments)[0]
        before = to_spectrum(start)
        kept = abs(before) > 1e-3 * abs(before).max()
        nu = (W[kept] / (2 * np.pi) + C / CENTRE) * 1e12
        return nu, *(abs(to_spectrum(out[name])[kept] / before[kept]) ** 2 for name in ("fields", "rejected_fields"))

    def test_flat_topped_cornell_filter_is_too_wide(self):
        """Not among the known differences: 10 nm asked; 11.0 nm for m = 2, 11.6 nm for m = 5."""
        asked = C / (CENTRE - 5) - C / (CENTRE + 5)
        for m, ratio in ((1, 1.0), (2, 1.0960), (5, 1.1579)):
            nu, power, _ = self.cornell_spectra(cornell.gaussian_spectral_filter, CENTRE, 10.0, m, False)
            self.assertAlmostEqual(math.log(2) ** (1 / (2 * m) - 0.5), ratio, 4)
            self.assertLess(abs(width(nu, power) * 1e-12 / asked / ratio - 1), 1e-3)

    def test_lyot_filter_squares_its_transmission(self):
        """Not among the known differences: the power transmission multiplies the field, so cos^4 instead of cos^2."""
        nu, power, rejected = self.cornell_spectra(cornell.Lyot_spectral_filter, CENTRE, 6.0, False)
        exact = gs.lyot_transmission(nu, 0.0088, 6e-3, CENTRE * 1e-9)
        self.agree(power, exact**2, 1e-10, exact)
        self.agree(rejected, (1 - exact) ** 2, 1e-10)
        self.assertGreater(deviation(power, exact), 0.24)  # 1/4 at half transmission

    def test_edge_filter(self):
        """The half-power wavelength is right; the floor is 1e-8 in power for an optical density of 4, asked as 1e-4."""
        lowpass = lambda fields, f0, *rest: cornell.edgepass_spectral_filter("lowpass", fields, f0, *rest)
        nu, power, rejected = self.cornell_spectra(lowpass, CENTRE, 0.5)
        k = np.argmin(abs(nu - C / CENTRE * 1e12))
        self.assertAlmostEqual(power[k], 0.5, 10)
        self.assertLess(abs(math.log10(power.min()) + 8), 1e-6)
        self.assertAlmostEqual((power + rejected)[k], 0.5 + (1 - math.sqrt(0.5)) ** 2, 9)  # 0.586: 41 % is lost


class DispersionUnits(Ports):
    def test_both_ways(self):
        """D and slope of silica from Sellmeier, sent through beta2 and beta3 and back: [P] p. 88."""
        for wavelength in (800e-9, 1310e-9, 1550e-9):
            nm = wavelength * 1e9
            beta2, beta3 = gs.glass_beta2(wavelength, gs.SILICA) * 1e27, gs.glass_beta3(wavelength, gs.SILICA) * 1e39  # ps^n/km
            d, slope = gs.material_dispersion(wavelength, gs.SILICA) * 1e6, gs.dispersion_slope(wavelength, gs.SILICA) * 1e-3  # ps/nm/km, ps/nm^2/km
            found = {
                "pyofss": (*pyofss_conversions.convert_dispersion_to_physical(d, slope, nm), *pyofss_conversions.convert_dispersion_to_engineering(beta2, beta3, nm)),
                "laserfun": (laserfun.D2_to_beta2(nm, d), laserfun.D3_to_beta3(nm, d, slope), laserfun.beta2_to_D2(nm, beta2), laserfun.beta3_to_D3(nm, beta3, beta2=beta2)),
            }
            for name, values in found.items():
                for value, exact in zip(values, (beta2, beta3, d, slope)):
                    with self.subTest(port=name, wavelength=nm):
                        self.agree(value, exact, 1e-9, 1.01 * exact, -exact)
            self.assertGreater(abs(slope / (slope - 2 * d / nm) - 1), 1e-2)  # forgetting 2 D/lambda would be seen

    def test_grating_in_engineering_units(self):
        """laserfun gives D and slope of the grating pair (ps/nm, ps/nm^2) from the exact beta."""
        d, slope = laserfun.TreacyCompressor(1000, incident_angle_degrees=35).calc_dispersion_D(CENTRE, GAP)
        beta2, beta3 = (2 * f(CENTRE * 1e-9, GAP, PERIOD, INCIDENCE) for f in (gs.grating_gdd, gs.grating_tod))
        self.agree(d, gs.d_from_beta2(beta2, CENTRE * 1e-9) * 1e3, 1e-9, -gs.d_from_beta2(beta2, CENTRE * 1e-9) * 1e3)
        self.agree(slope, gs.slope_from_betas(beta2, beta3, CENTRE * 1e-9) * 1e-6, 1e-6)


class NumbersToCheckWithAPocketCalculator(unittest.TestCase):
    def near(self, value, printed, relative):
        self.assertLess(abs(value / printed - 1), relative, f"{value} against {printed}")

    def test_pulses(self):
        self.near(gs.GAUSSIAN_PRODUCT, 0.441, 1e-3)  # [P] p. 68
        self.near(gs.SECH_PRODUCT, 0.315, 1e-3)
        self.near(gs.shortest(1, 2), 0.45, 0.01)  # lowest point of the blue curve, [P] p. 85
        self.near(-gs.best_gdd(1, 2), 0.4, 1e-9)  # and its place
        self.near(gs.gaussian_peak_power(2e-9, 10e-15), 188e3, 2e-3)  # the oscillator of [J] fig. 4.10: 2 nJ, 10 fs

    def test_filters(self):
        self.near(gs.cascade_narrowing(10, 1), 0.32, 0.02)  # read on [W] p. 65
        self.near(gs.cascade_narrowing(10, 2), 0.56, 0.01)
        self.near(gs.cascade_narrowing(10, 10), 0.89, 0.01)

    def test_silica(self):
        self.near(gs.refractive_index(1550e-9, gs.SILICA), 1.444, 1e-3)  # [P] p. 92, left
        self.near(gs.group_index(600e-9, gs.SILICA), 1.478, 1e-3)
        self.near(gs.material_dispersion(600e-9, gs.SILICA) * 1e6, -290, 0.02)  # [P] p. 92, right
        low, high = 1.2e-6, 1.4e-6
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if gs.material_dispersion(middle, gs.SILICA) < 0 else (low, middle)
        self.near(low, 1273e-9, 2e-3)  # dotted line of [P] p. 92
        self.near(gs.glass_beta2(800e-9, gs.SILICA) * 1e27, 36.2, 2e-3)  # ps^2/km or fs^2/mm


if __name__ == "__main__":
    unittest.main()
