"""Each correction of pyLaserPulse against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fibre_simulator.compat.pylaserpulse import base_components as bc, data_paths, grid, pulse
from fibre_simulator.compat.pylaserpulse.catalogue_components import active_fibres as af, fibre_components as fc, passive_fibres as pf
from fibre_simulator.corrected import pylaserpulse as fixed
from tests.theory import erbium_solutions as es, gratings_solutions as gs

DATA = Path(__file__).resolve().parents[3] / "pyLaserPulse-main/pyLaserPulse/data"  # the author's tables: not in this repository
PLACES = (("fibres", "cross_sections", "cross_sections"), ("materials", "loss_spectra", "loss_spectra"), ("materials", "Raman_profiles", "Raman_profiles"),
          ("materials", "reflectivities", "reflectivity_spectra"), ("materials", "Sellmeier_coefficients", "Sellmeier_coefficients"))
HBAR, LIGHT = 1.054571817e-34, 299792458.0
power, shift, back = lambda a: abs(a) ** 2, np.fft.fftshift, np.fft.ifftshift


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def new_grid(centre=1040, low=900, high=1250, span=10e-12):
    return quiet(grid.grid, centre * 1e-9, [low * 1e-9, high * 1e-9], span)


def new_pulse(g, duration=1e-12, peak=1e9, shape="Gauss", **k):
    return quiet(pulse.pulse, duration, [peak, 0.0], shape, 40e6, g, **k)


def fwhm(x, y):
    i, half = np.nonzero(y > y.max() / 2)[0], y.max() / 2
    at = lambda m, n: np.interp(half, [y[m], y[n]], [x[m], x[n]])
    return at(i[-1] + 1, i[-1]) - at(i[0] - 1, i[0])


def derivative(g, phase, order, band=6e13):
    x = g.omega[abs(g.omega) < band] * 1e-15
    return np.polynomial.polynomial.Polynomial.fit(x, phase[abs(g.omega) < band], 7).deriv(order)(0)


def pumped(watt, wavelength, width, both):
    light = {"co_pump_power": watt, "co_pump_wavelength": wavelength, "co_pump_bandwidth": width}
    return {**light, "counter_pump_power": 0} if both else light


def ytterbium(g, length, watt, both, low=900e-9, high=930e-9, points=2**9, **k):
    return quiet(af.nLight_Yb1200_4_125, g, length, 1e80, 40e6, points, [low, high], pumped(watt, 915e-9, 1e-9, both), **k)


def erbium(g, length, watt, both, rate=40e6, ions=4.75e24):
    """Core-pumped fibre of 2.9 um; the zeros of the table are replaced, so that the port alone runs."""
    m, table = data_paths.materials, np.loadtxt(data_paths.fibres.cross_sections.Er_silica)
    table[:, 1:] = np.maximum(table[:, 1:], 1e-32)
    with tempfile.TemporaryDirectory() as folder:
        np.savetxt(folder + "/Er.dat", table, delimiter="\t")
        return quiet(bc.step_index_active_fibre, g, length, m.loss_spectra.silica, m.Raman_profiles.silica, 2.9e-6, 0.2963, 1e80, 2.33e-20, 0.18, 1e-5, ions,
                     folder + "/Er.dat", rate, 2**9, [960e-9, 1000e-9], m.Sellmeier_coefficients.silica, pumped(watt, 980e-9, 1e-10, both), lifetime=10e-3)


def amplified(f, g, watt, signal, rate=40e6):
    """Continuous signal on x, no spontaneous emission: signal and pump left (W), decays per second, coefficients of the two waves."""
    p, share = new_pulse(g), g.t_range * rate
    p.repetition_rate = rate
    p.field = np.array([np.full(g.points, np.sqrt(signal / share)), np.zeros(g.points)], complex)
    p.ASE_scaling = f.pump.ASE_scaling = 0.0
    if f.boundary_value_solver:
        f.counter_pump.ASE_scaling = 0.0
    out = np.sum(np.mean(power(quiet(f.propagate, p).field), axis=1)) * share
    left, s = np.sum(f.pump.propagated_spectrum) * np.ravel(f.pump.dOmega)[0] * rate, f.stacks
    k = [s.slices["co_pump"].start + int(np.argmin(abs(f.pump.lambda_window - f.pump.lambda_c))), 0]
    decays = f.N_tot * np.pi * f.core_diam**2 / 4 * f.inversion_vs_distance.mean() / 100 * f.L / f.lifetime if f.boundary_value_solver else np.nan
    return out, left, decays, k


def closed(f, g, watt, signal, k, own):
    """Signal output of the two-level model: coefficients of the copy as it runs (``own``), or Gaussian modes over the doped core."""
    s, area = f.stacks, np.pi * f.core_diam**2 / 4
    if own:
        overlap, seen = s.overlaps[k], s.inversion_abs_coeff[k] * s.energy_window[k] / (s.abs_cs[k] * s.dOmega[k])
    else:
        width = [f.pump_effective_MFD[k[0] - s.slices["co_pump"].start] / 2, shift(f.effective_MFD)[0] / 2]
        overlap = es.gaussian_overlap(f.core_diam / 2, np.array(width))
        seen = overlap / area
    scale = s.energy_window[k] * f.N_tot * overlap / seen / f.lifetime
    a, e = (f.N_tot * overlap * x[k] for x in (s.abs_cs, s.em_cs))
    return es.two_level_output([watt, signal], scale, a, e, f.L)[0][1]


@unittest.skipUnless(DATA.is_dir(), "the author's data files are not on this machine")
class Corrections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = [(space, dict(vars(space))) for space in (data_paths.fibres, data_paths.materials)]
        for group, name, folder in PLACES:
            files = {f.stem: str(f) for f in (DATA / group / folder).glob("*.dat")}
            old = getattr(getattr(data_paths, group), name, None)
            setattr(getattr(data_paths, group), name, type(data_paths.materials)(**{**(vars(old) if old else {}), **files}))

    @classmethod
    def tearDownClass(cls):
        for space, content in cls.saved:
            vars(space).clear()
            vars(space).update(content)

    def verify(self, names, measure, exact, tolerance, gap):
        """``tolerance`` with the corrections ``names`` alone and with all of them; at least ``gap`` without them; relative, except at 0."""
        names, scale = {names} if isinstance(names, str) else names, abs(exact) or 1

        def off():
            np.random.seed(3)
            with np.errstate(all="ignore"):
                return abs(measure() - exact) / scale

        before = off()
        self.assertFalse(before < gap, before)  # not a number counts as wrong
        for options in ({"only": names}, {}):
            with fixed.corrections.applied(**options):
                self.assertLess(off(), tolerance)
        with fixed.corrections.applied(without=names):
            self.assertFalse(off() < gap)
        np.testing.assert_equal(off(), before)

    def test_erbium_cross_sections(self):
        g, sigma = new_grid(1550, 1450, 1650), 0.0

        def bad():
            f = quiet(af.OFS_EDF07_PM, g, 0.5, 40e6, 2**8, [950e-9, 1650e-9], {"co_pump_power": 0.3, "co_pump_wavelength": 980e-9, "co_pump_bandwidth": 1e-9})
            return np.sum(~np.isfinite([f.signal_emission_cs, f.signal_absorption_cs]))

        self.verify("erbium-cross-sections", bad, sigma, 0.5, 100)

    def test_other_cross_sections_do_not_change(self):
        g, name = new_grid(), str(DATA / "fibres/cross_sections/Yb_Al_silica.dat")
        load = lambda: fixed.utils.load_cross_sections(name, "\t", g.lambda_window, 1e-9)[:2]
        before = load()
        with fixed.corrections.applied():
            np.testing.assert_allclose(load(), before, rtol=1e-12)

    def test_erbium_lifetime(self):
        g, pump = new_grid(1550, 1450, 1650), {"co_pump_power": 0.3, "co_pump_wavelength": 980e-9, "co_pump_bandwidth": 1e-9}
        for fibre in fixed.ERBIUM:
            extra = (1e-2,) if fibre in (af.OFS_R37003, af.Nufern_EDFC_980_HP, af.Thorlabs_Liekki_M5_980_125) else ()
            with self.subTest(fibre.__name__):  # decay of the upper level between two pulses
                self.verify("erbium-lifetime", lambda: quiet(fibre, g, 0.5, *extra, 40e6, 2**8, [950e-9, 1650e-9], pump).lifetime, 10e-3, 1e-12, 0.8)

    def test_photon_noise(self):
        for span in (5e-12, 40e-12):
            g = new_grid(span=span)

            def photons():
                n = power(np.fft.fft(new_pulse(g, peak=0.0).field)) * g.dt / g.points / (HBAR * shift(g.omega_window))
                return n[:, shift(g.sim_idx_mask)].mean()

            with self.subTest(g.points):
                self.verify("photon-noise-scale", photons, 1, 1e-9, 0.99)

    def test_photon_noise_topped_up(self):
        g = new_grid()

        def photons():
            p, one = new_pulse(g, peak=0.0), HBAR * shift(g.omega_window * g.sim_idx_mask) * g.points / g.dt
            p.field = np.fft.ifft(np.sqrt(start * one) * np.exp(2j * np.pi * np.random.rand(2, g.points)))
            p.add_OPPM_noise(g, topup=True)
            return (power(np.fft.fft(p.field)) * g.dt / g.points / (HBAR * shift(g.omega_window)))[:, shift(g.sim_idx_mask)].mean()

        for start, tolerance in ((0.0, 1e-9), (0.5, 0.05), (1.0, 1e-9)):  # photons already there
            with self.subTest(start):
                if start < 1:
                    self.verify("photon-noise-scale", photons, 1, tolerance, 0.95 - start)
                else:
                    with fixed.corrections.applied():
                        self.assertAlmostEqual(photons(), 1, 6)

    def emission(self, length, span=5e-12, kept=1.0, pulses=1):
        """Photons per mode at 1040 nm in 24 steps with the pump of 20 W: emission over n_sp (G - 1), field over kept + n_sp (G - 1)."""
        g = new_grid(span=span)
        f = ytterbium(g, length, 20.0, True, high=1250e-9, points=2**10)
        f.num_steps = 24
        field = 0
        for _ in range(pulses):
            p = new_pulse(g, peak=1e-6)
            p.field = p.field * np.sqrt(kept)
            field = field + power(np.fft.fft(quiet(f.propagate, p).field[1])) * g.dt / g.points / (HBAR * shift(g.omega_window)) / pulses
        n2, i = f.inversion_vs_distance.mean() / 100, np.argmin(abs(f.pump.lambda_window - 1040e-9))
        exact = lambda overlap, a, e: es.spontaneous_photons(n2, f.N_tot * overlap * a, f.N_tot * overlap * e, length)
        lam = shift(g.lambda_window) * 1e9
        near = np.nonzero((abs(lam - 1040) < 30) & (abs(lam - 1040) > 4))[0]
        noise = [kept + exact(f.signal_overlaps[j], f.signal_absorption_cs[j], f.signal_emission_cs[j]) for j in near]
        found = f.pump.propagated_spectrum[0, i] * 40e6 * 2 * np.pi / f.pump.energy_window[i]
        return found / exact(f.pump_overlaps[i], f.pump_absorption_cs[i], f.pump_emission_cs[i]), field[near].mean() / np.mean(noise)

    def test_spontaneous_emission(self):
        self.verify("ase-density", lambda: self.emission(2e-3)[0], 1, 0.01, 5)
        self.verify({"ase-density", "photon-noise-scale"}, lambda: self.emission(2e-2, 20e-12)[1], 1, 0.05, 0.5)

    def test_spontaneous_emission_after_a_loss(self):
        """Input noise of 0.1 photon per mode: 0.1 + n_sp (G - 1); with a whole photon taken off, nearly nothing would be left."""
        self.verify({"ase-density", "photon-noise-scale"}, lambda: self.emission(5e-2, 20e-12, 0.1, 8)[1], 1, 0.08, 2)
        with fixed.corrections.applied():
            keep, fixed.one_photon_at_most = fixed.one_photon_at_most, lambda grid, field: grid.energy_window_shift / grid.dOmega
            try:
                self.assertLess(self.emission(5e-2, 20e-12, 0.1, 8)[1], 0.2)
            finally:
                fixed.one_photon_at_most = keep

    def test_photon_of_the_field_counted_once(self):
        """The full emission on top of the photon per mode would give G + n_sp (G - 1)."""
        with fixed.corrections.applied():
            np.random.seed(3)
            right = self.emission(2e-2, 20e-12)[1]
            keep, fixed.beyond_noise = fixed.beyond_noise, lambda ase, g, held: ase
            try:
                twice = self.emission(2e-2, 20e-12)[1]
            finally:
                fixed.beyond_noise = keep
        self.assertLess(abs(right - 1), 0.05)
        self.assertGreater(twice, 1.25)

    def test_photon_balance(self):
        """Signal photons gained and decays, over pump photons lost; then the saturated gain."""
        g, photon = new_grid(span=5e-12), es.photon(np.array([915e-9, 1040e-9]))

        def balance():
            out, left, decays, _ = amplified(ytterbium(g, 1.0, 1.0, True), g, 1.0, 1e-3)
            return ((out - 1e-3) / photon[1] + decays) / ((1.0 - left) / photon[0])

        def gain():
            f = ytterbium(g, 1.0, 1.0, True)
            out, _, _, k = amplified(f, g, 1.0, 1e-3)
            return out / closed(f, g, 1.0, 1e-3, k, own=False)

        self.verify("inversion-area", balance, 1, 2e-3, 0.05)
        self.verify({"inversion-area", "signal-overlap"}, gain, 1, 5e-3, 0.15)

    def test_photon_balance_of_erbium(self):
        g, photon = new_grid(1550, 1450, 1650, 2e-12), es.photon(np.array([980e-9, 1550e-9]))
        rate = 0.5 / g.t_range

        def balance():
            out, left, decays, _ = amplified(erbium(g, 3.0, 0.1, True, rate), g, 0.1, 1e-3, rate)
            return ((out - 1e-3) / photon[1] + decays) / ((0.1 - left) / photon[0])

        self.verify("inversion-area", balance, 1, 2e-3, 0.4)

    def test_saturation_energy(self):
        g = new_grid(span=5e-12)
        f = lambda: ytterbium(g, 0.1, 1.0, False)
        n = f()
        exact = HBAR * shift(g.omega_window)[0] * np.pi * n.core_diam**2 / 4 / (n.signal_absorption_cs + n.signal_emission_cs)[0]
        self.verify("inversion-area", lambda: (lambda x: x.Esat[0] * x.signal_overlaps[0])(f()), exact, 1e-9, 0.05)

    def test_photon_balance_of_a_wide_core(self):
        """Cladding pumped, core of 40 um for the pump, mode computed with 20 um."""
        g, photon = new_grid(span=5e-12), es.photon(np.array([976e-9, 1040e-9]))

        def balance():
            f = quiet(af.NKT_DC_200_40_PZ_YB, g, 0.4, 40e6, 2**8, [960e-9, 1000e-9], pumped(50.0, 976e-9, 2e-9, True))
            out, _, decays, _ = amplified(f, g, 50.0, 0.1)
            w = f.pump.omega_window
            lost = 50.0 / photon[0] - np.sum(f.pump.propagated_spectrum / (HBAR * w)) * np.ravel(f.pump.dOmega)[0] * 40e6
            return ((out - 0.1) / photon[1] + decays) / lost

        self.assertGreater(abs(balance() - 1), 0.1)  # each fibre takes seconds: the modes of the cladding
        with fixed.corrections.applied(only={"inversion-area"}):
            self.assertLess(abs(balance() - 1), 0.01)

    def test_doped_fibre_step(self):
        """No ions, no birefringence, constant dispersion: duration of a Gaussian pulse after 1 m."""
        g, t0 = new_grid(1550, 1400, 1730, 20e-12), 200e-15

        def width():
            f = erbium(g, 1.0, 0.1, False, ions=1.0)
            f.override_dispersion_using_Taylor_coefficients([-20e-27])
            p = new_pulse(g)
            p.field = np.array([1e-3 * np.exp(-2 * np.log(2) * (g.time_window / t0) ** 2), 0 * g.time_window], complex)
            return fwhm(g.time_window, power(quiet(f.propagate, p).field[0]))

        self.verify("doped-fibre-step", width, t0 * np.sqrt(1 + (4 * np.log(2) * 20e-27 / t0**2) ** 2), 2e-3, 0.7)

    def test_gain_step(self):
        """Weak signal, strong pump: decibels away from the closed form with the coefficients of the copy as it runs."""
        g = new_grid(span=5e-12)
        for both in (False, True):

            def gap():
                f = ytterbium(g, 0.3, 5.0, both)
                out, _, _, k = amplified(f, g, 5.0, 1e-6)
                return 10 * np.log10(out / closed(f, g, 5.0, 1e-6, k, own=True))

            with self.subTest(both_ways=both):
                self.verify("gain-step", gap, 0, 0.01, 1)

    def test_signal_overlap(self):
        g = new_grid(span=5e-12)
        f = lambda: ytterbium(g, 0.1, 1.0, False)
        n = f()
        self.verify("signal-overlap", lambda: f().signal_overlaps[0], es.gaussian_overlap(n.core_diam / 2, shift(n.effective_MFD)[0] / 2), 1e-9, 0.15)
        self.verify("signal-overlap", lambda: f().pump_overlaps[9], es.gaussian_overlap(n.core_diam / 2, n.pump_effective_MFD[9] / 2), 1e-9, 0.1)

    def test_temporal_gain(self):
        """Energy at the input 0.2 Esat, small-signal gain exp(2) in 0.1 m: gain at the rear of the pulse."""
        g = new_grid(span=10e-12)
        a = np.exp(-2 * np.log(2) * (g.time_window / 1e-12) ** 2)
        a = np.array([a * np.sqrt(0.2e-6 / (np.sum(a**2) * g.dt)), 0 * a], complex)
        i = np.argmin(abs(g.time_window - 1.2e-12))
        past = np.cumsum(power(a[0]))[i] * g.dt

        def rear():
            f, s = ytterbium(g, 0.1, 1.0, False, time_domain_gain=True), np.fft.fft(a)
            f.Esat = np.full(g.points, 1e-6)
            for _ in range(2000):
                s = f._propagation_func(s, 0.1 / 2000, np.full(g.points, 20.0))
            return power(np.fft.ifft(s)[0, i] / a[0, i])

        self.verify("temporal-gain", rear, es.gain_along_the_pulse(past, 1e-6, np.exp(2)), 5e-3, 0.9)

    def test_emission_and_pump_through_a_component(self):
        g = new_grid(span=5e-12)
        omega, flat = np.linspace(g.omega_window.min(), g.omega_window.max(), 64)[1:-1], np.ones((2, 62))
        self.verify("component-ase-loss", lambda: bc.component(0.5, 1.0, g.lambda_c, 1, 0, 0, g, 0).propagate_spectrum(flat, omega).mean(), 0.5, 1e-9, 0.4)
        for angle in (np.pi / 4, -np.pi / 4):  # half of unpolarised light goes through a polariser
            made = lambda: bc.component(0.0, 1.0, g.lambda_c, 1e-9, angle, 0, g, 0).propagate_spectrum(flat, omega).sum(axis=0).mean() / 2
            self.verify("incoherent-polarisation", made, 0.5, 1e-6, 0.9)

    def test_shares_of_the_emission(self):
        g = new_grid(1550, 1450, 1650, 2e-12)
        rate = 0.5 / g.t_range
        self.verify("ase-share", lambda: erbium(g, 0.1, 0.1, True, rate).pump.ASE_scaling + g.t_range * rate, 1, 1e-9, 0.4)

    def test_raman_weight(self):
        g = new_grid(low=700, high=2000, span=5e-12)
        self.verify("raman-weight", lambda: (quiet(pf.PM980_XP, g, 1.0, 1e-6).Raman[0, 0] * g.dt).real, 1, 1e-9, 1)

    def test_polarisation_instability(self):
        """Weak wave across a strong one over a beat length: u' = -i [(s - q) u + q u*], q = gamma P/3, s = +-dbeta."""
        g, dbeta, start = new_grid(span=2e-12), 2 * np.pi, np.exp(0.7j)

        def gain(make, ratio, axis):
            f = make()
            f.beat_length, f.fR, f.linear_operator, f.N_tot = np.ones(g.points), 0.0, 0 * f.linear_operator, 1e-9
            f.self_steepening = -1j * f.gamma * np.ones((2, g.points))
            a = np.full(2, 1e-3 * start) * np.sqrt(ratio * 1.5 * dbeta / f.gamma)
            a[axis] = abs(a[axis]) * 1e3
            p = new_pulse(g)
            p.field, p.dz = np.repeat(a[:, None], g.points, 1), 1e-3
            return np.log(power(quiet(f.propagate, p).field[1 - axis, 0] / a[1 - axis]))

        passive = lambda: quiet(pf.PM980_XP, g, 1.0, 1e-7)
        doped = [lambda both=both: ytterbium(g, 1.0, 1e-9, both) for both in (False, True)]
        together = "polarisation-coupling-phase", {"polarisation-coupling-phase", "doped-fibre-step"}
        for title, make, names in (("passive", passive, together[0]), ("co-pumped", doped[0], together[1]), ("boundary values", doped[1], together[0])):
            for ratio, axis in ((1.5, 0), (1.5, 1), (0.7, 0)):  # x slow: only a pump on the fast axis is unstable, above 1
                q, s = ratio * dbeta / 2, dbeta * (1 if axis else -1)
                k = np.sqrt(complex(s * (s - 2 * q)))
                u = np.cos(k) * start + np.sin(k) / k * ((s - 2 * q) * start.imag - 1j * s * start.real)
                with self.subTest(title, power_over_critical=ratio, pump="xy"[axis]):
                    self.verify(names, lambda: gain(make, ratio, axis), np.log(power(u)), 0.01, 0.5)

    def test_fibre_dispersion(self):
        for fibre, g, args in ((pf.PM980_XP, new_grid(span=20e-12), (1e-6,)), (pf.SMF_28, new_grid(1550, 1350, 1800, 20e-12), (1e80, 1e-6))):
            f = quiet(fibre, g, 1.0, *args)
            for order in (3, 4):
                exact = derivative(g, f.beta_2 * 1e30, order - 2)
                with self.subTest(fibre.__name__, order=order):
                    self.verify("fibre-dispersion", lambda: derivative(g, back(quiet(fibre, g, 1.0, *args).linear_operator.imag.mean(axis=0)), order), exact, 0.03, 1.5)

    def compressor(self, g, gap=1e-3):
        return bc.grating_compressor(0.0, 200e-9, data_paths.materials.reflectivities.gold, 1040e-9, 1, 0, 0, 0, gap, np.radians(35), 1000.0, g)

    def test_grating_phase_and_angle(self):
        g, args = new_grid(low=960, high=1130, span=40e-12), (1040e-9, 1e-3, 1e-6, np.radians(35))

        def applied(order):
            c = self.compressor(g)
            c.make_phase()
            return derivative(g, -np.unwrap(np.angle(back(c.phase[0]))), order, 4e13)

        self.verify("grating-phase", lambda: applied(2), 2 * gs.grating_gdd(*args) * 1e30, 1e-3, 0.9)
        self.verify({"grating-phase", "grating-angle"}, lambda: applied(3), 2 * gs.grating_tod(*args) * 1e45, 3e-3, 1)
        self.verify("grating-angle", lambda: derivative(g, self.compressor(g).beta_2 * 1e30, 1, 4e13), 2 * gs.grating_tod(*args) * 1e45, 1e-3, 0.1)

    def test_grating_efficiency(self):
        g = new_grid(low=960, high=1130, span=40e-12)
        i, a, d, b = np.argmin(abs(g.lambda_window - 980e-9)), np.radians(35), 1e-6, np.arcsin(0.52)
        out = gs.diffraction_angle(g.lambda_window[i], d, a)
        x = np.pi * np.cos(a) / np.cos(a - b) * (np.cos(b) - np.sin(b) / np.tan((a + out) / 2))
        self.verify("grating-efficiency", lambda: back(self.compressor(g).diff_efficiency[0])[i] ** 4, (np.sin(x) / x) ** 8, 1e-9, 0.05)

    def test_fibre_compressor(self):
        """The pulse has the chirp that this fibre gives: no length of it can compress it."""
        g, m = new_grid(span=20e-12), data_paths.materials

        def width():
            f = quiet(bc.step_index_fibre_compressor, g, 1.0, m.loss_spectra.silica, m.Raman_profiles.silica, 5.5e-6, 0.12, 2.7e-3, 2.19e-20, 0.18, 1e-5, m.Sellmeier_coefficients.silica)
            p = new_pulse(g, 300e-15)
            p.field = np.fft.ifft(np.fft.fft(p.field) * np.exp(-0.5j * shift(f.beta_2[g.midpoint] * g.omega**2)))
            return fwhm(g.time_window, power(f.propagate(p).field[0]))

        t0 = 300e-15 / (2 * np.sqrt(np.log(2)))
        b2 = quiet(pf.PM980_XP, g, 1.0, 1e-6).beta_2[g.midpoint]
        self.verify("fibre-compressor-length", width, 300e-15 * np.sqrt(1 + (b2 / t0**2) ** 2), 0.01, 0.3)

    def test_list_of_coefficients(self):
        g = new_grid(span=40e-12)

        def second():
            betas = [0.2e-24]
            quiet(pf.PM980_XP, g, 1.0, 1e-6).override_dispersion_using_Taylor_coefficients(betas)
            bc.component(0.0, 1.0, g.lambda_c, 1, 0, 0, g, 0, beta_list=betas)
            p = new_pulse(g)
            return power(bc.component(0.0, 1.0, g.lambda_c, 1, 0, 0, g, 0, beta_list=betas).propagate(p).field[0]).max() / 1e9

        self.verify("dispersion-list", second, (1 + (4 * np.log(2) * 0.2) ** 2) ** -0.5, 1e-3, 0.5)

    def test_measured_spectrum(self):
        """Second-moment duration after two equal elements of normal dispersion: T^2 = T0^2 + (2 phi2)^2 <omega^2>."""
        g = new_grid(span=40e-12)
        x = np.linspace(1000, 1080, 2001)
        level = np.exp(-4 * np.log(2) * ((LIGHT / x * 1e9 - LIGHT / 1040e-9) / 4.4e12) ** 2)
        rms = lambda a: np.sqrt(np.average(g.time_window**2, weights=power(a)) - np.average(g.time_window, weights=power(a)) ** 2)
        with tempfile.TemporaryDirectory() as folder:
            np.savetxt(folder + "/s.dat", np.c_[x, 10 * np.log10(level + 1e-6)], delimiter="\t")
            make = lambda b: quiet(pulse.pulse_from_measured_PSD, g, folder + "/s.dat", b, 40e6, 1e-4, [1e9, 1e-9])
            short, first = rms(make(0.0).field[0]), rms(make(1e-26).field[0])
            element = lambda p: bc.component(0.0, 1.0, g.lambda_c, 1, 0, 0, g, 0, beta_list=[1e-26]).propagate(p).field[0]
            self.verify("measured-spectrum-chirp-sign", lambda: rms(element(make(1e-26))), np.sqrt(4 * first**2 - 3 * short**2), 1e-3, 0.5)

    def test_durations(self):
        g = new_grid()
        for order in (4, 6, 10):
            with self.subTest(order):
                self.verify("supergaussian-duration", lambda: fwhm(g.time_window, power(new_pulse(g, order=order).field[0])) * 1e12, 1, 1e-3, 0.4)
        with fixed.corrections.applied():
            self.assertAlmostEqual(fwhm(g.time_window, power(new_pulse(g).field[0])) * 1e12, 1, 3)
        k = np.argmin(abs(g.time_window - 1e-12))
        self.verify("sech-duration", lambda: power(new_pulse(g, shape="sech").field[0])[k] / 1e9, 1 / np.cosh(2 * np.arccosh(2**0.5) * g.time_window[k] * 1e12) ** 2, 1e-4, 5e-3)

    def test_one_power_for_both_axes(self):
        """A single peak power feeds both polarisations, as in the original, with noise on top."""
        g = new_grid()
        for shape, order in (("Gauss", 2), ("Gauss", 6), ("sech", 2)):
            with self.subTest(shape, order=order), fixed.corrections.applied():
                field = quiet(pulse.pulse, 1e-12, 1e3, shape, 40e6, g, order=order, quantum_noise_seed=1).field
                self.assertEqual(field.shape, (2, g.points)); np.testing.assert_allclose(power(field).max(axis=1), 1e3, rtol=1e-3)

    def test_step_limit(self):
        """Parametric gain, 1 W continuous wave, 4 km of constant dispersion: 1 + (gamma P sinh(g L)/g)^2."""
        g, b2, length = new_grid(1550, 1500, 1600, 50e-12), -20e-27, 4000.0

        def gain():
            f = quiet(pf.SMF_28, g, length, 1e80, 1e-5)
            f.fR, f.loss = 0.0, 0 * f.loss
            f.override_dispersion_using_Taylor_coefficients([b2])
            f.self_steepening = -1j * f.gamma * np.ones((2, g.points))
            k = round(np.sqrt(2 * f.gamma / abs(b2)) / g.dOmega)
            a = np.zeros((2, g.points), complex)
            a[0] = 1 + 1e-5 * np.exp(1j * k * g.dOmega * g.time_window)
            kappa = b2 * (k * g.dOmega) ** 2 / 2
            rate = np.sqrt(-kappa * (kappa + 2 * f.gamma))
            exact = 1 + (f.gamma / rate * np.sinh(rate * length)) ** 2
            return 10 * np.log10(power(np.fft.fft(f._propagation(1.0, a)[0][0])[k] / g.points) / 1e-10 / exact)  # dB

        self.verify("step-limit", gain, 0, 0.005, 0.1)

    def test_loss_in_decibels(self):
        g = new_grid()
        loss = lambda c: -10 * np.log10(c.component.transmission_spectrum.max())
        make = lambda **k: quiet(fixed.with_loss, fc.Opneti_PM_isolator_WDM_hybrid, g, 0.1, 0.1, 1040e-9, **k)
        self.assertAlmostEqual(loss(make(loss_dB=0.52)), 0.52, 3)
        self.assertAlmostEqual(loss(make()), -10 * np.log10(1 - 0.52), 3)  # catalogue number kept: a fraction
        with self.assertRaises(ValueError):  # a measured table replaces its number
            fixed.with_loss(fc.Opneti_high_power_PM_isolator, g, 0.1, 0.1, loss_dB=1)

    def test_every_correction_has_a_name_and_a_reason(self):
        used = set().union(*(names for names, _, _ in fixed.corrections._replacements))
        self.assertEqual(used, set(fixed.corrections.names))


if __name__ == "__main__":
    unittest.main()
