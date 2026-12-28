"""Each correction of Cornell MMTools against a closed form: within tolerance with it, outside without it, port unchanged afterwards."""

import contextlib
import io
import math
from pathlib import Path
import re
import tempfile
import unittest
import warnings

import mpmath as mp
import numpy as np
from scipy.io import loadmat, savemat

from fibre_simulator.compat.cornell import (
    components, dechirping, fibre_building, judd_ofelt_fit, propagation, pulse, pulse_compressor_search, pulse_compressors, pulse_stretchers, spectral_filters,
)
from fibre_simulator.corrected import cornell as fixed
from tests.compat.cornell.judd_ofelt_fit_cases import TABLES
from tests.theory import gratings_solutions as gs, modes_solutions as ms, run_erbium

C, F0 = 299792.458, 299792.458 / 1030  # nm THz, THz
N, DT = 2**12, 0.02
T = (np.arange(N) - N / 2) * DT
DW = 2 * np.pi / (N * DT)
spectrum = lambda a: np.fft.fftshift(np.fft.ifft(np.ravel(a)))


def width(x, y):
    """Full width at half maximum of one peak, by linear interpolation."""
    x, y = np.ravel(x), np.ravel(y) / np.max(y)
    i, j = np.flatnonzero(y >= 0.5)[[0, -1]]
    return abs(np.interp(0.5, y[[j + 1, j]], x[[j + 1, j]]) - np.interp(0.5, y[[i - 1, i]], x[[i - 1, i]]))


def curvature(phasor, k):
    """Second derivative of the phase at the centre of the grid."""
    p = phasor[N // 2 + np.array([-k, 0, k])]
    return np.angle(p[2] * p[0] * np.conj(p[1]) ** 2) / (k * DW) ** 2


def passed(filter, n=2**14, dt=0.05):
    """Frequencies and power transmissions, both outputs, of a filter hit by an impulse."""
    field = np.zeros((n, 1), complex)
    field[n // 2] = n
    out = filter({"fields": field, "dt": dt})[0]
    return F0 + (np.arange(n) - n / 2) / (n * dt), *(abs(spectrum(out[k])) ** 2 for k in ("fields", "rejected_fields"))


class Cornell(unittest.TestCase):
    def each(self, name, found, exact, relative, error):
        """``error``: the least relative deviation without the correction, None if the port stops."""
        exact = np.asarray(exact, float)
        deviation = lambda: float(np.max(abs(np.ravel(found()) - exact) / np.where(exact == 0, 1, abs(exact))))

        def wrong():
            if error is None:
                with self.assertRaises((NameError, ValueError)):
                    found()
            else:
                self.assertGreater(deviation(), error)

        with fixed.corrections.applied():
            self.assertLess(deviation(), relative)
        with fixed.corrections.applied(only={name}):
            self.assertLess(deviation(), relative)
        with fixed.corrections.applied(without={name}):
            wrong()
        wrong()

    # ------------------------------------------------------------- filters and pulses
    def test_spatial_filter(self):
        """Gaussian mode of radius w: the kept field is int exp(-2 r^2/w^2) exp(-ln2 r^2/(2 h^2)), half the power passing at r = h."""
        x, w, h = np.linspace(-40, 40, 401), 8.0, 5.0
        mode = np.exp(-(x[:, None] ** 2 + x**2) / w**2)
        self.each("spatial-filter", lambda: components.calc_filter_matrix(mode, x, h, (0, 0), "Gaussian"), 1 / (1 + math.log(2) * w**2 / (4 * h**2)), 1e-10, 0.4)
        pinhole = lambda: components.calc_filter_matrix(mode, x, h, (0, 0), "pinhole").item()
        before = pinhole()
        with fixed.corrections.applied():
            self.assertEqual(pinhole(), before)

    def test_lyot_filter(self):
        half = C * 1e-9 / (2 * 0.0088 * 6e-3)  # c/(2 dn L), THz
        def found():
            f, kept, lost = passed(lambda a: spectral_filters.Lyot_spectral_filter(a, F0, 1030, 6, False, 0.0088), N)
            near = abs(f - F0) < 0.9 * half
            return np.interp(F0 + half / 2, f, kept), np.interp(F0 + half / 2, f, lost), width(f[near], kept[near])
        self.each("lyot-filter", found, [0.5, 0.5, half], 1e-3, 0.2)

    def test_edge_filter(self):
        def found():
            f, kept, lost = passed(lambda a: spectral_filters.edgepass_spectral_filter("lowpass", a, F0, 1030), dt=0.01)
            return -math.log10(kept[0]), np.max(abs(kept + lost - 1))
        self.each("edge-filter", found, [4, 0], 1e-9, 0.4)

    def test_flat_filter(self):
        for m, error in ((2, 0.09), (5, 0.15)):
            with self.subTest(m):
                def found():
                    f, kept, _ = passed(lambda a: spectral_filters.gaussian_spectral_filter(a, F0, 1030, 10, m))
                    return width(C / f, kept)
                self.each("flat-filter", found, 10, 1e-3, error)

    def test_flat_pulses(self):
        for m, error in ((2, 0.09), (5, 0.15)):
            with self.subTest(m):
                def found():
                    a = pulse.build_MMgaussian(1, N * DT, 1, 1, N, ("ifft", 0), 1, 0, m)["fields"]
                    b = pulse.build_MMspectralGaussian(1, 200, 1, 1, N, ("ifft", 0), 1, 0, m)["fields"]
                    f = (np.arange(N) - N / 2) / 200
                    return width(T, abs(a) ** 2), np.sum(abs(a) ** 2) * DT * 1e-3, width(f, abs(spectrum(b)) ** 2)
                self.each("flat-pulses", found, 1, 1e-3, error)

    def test_a_gaussian_keeps_every_bit(self):
        calls = (lambda: pulse.build_MMgaussian(1, 20, 1, 2, 256)["fields"], lambda: pulse.build_MMspectralGaussian(1, 20, 1, 1, 256)["fields"],
                 lambda: spectral_filters.gaussian_spectral_filter({"fields": np.exp(-T[:, None] ** 2), "dt": DT}, F0, 1030, 10)[0]["fields"])
        for call in calls:
            before = call()
            with fixed.corrections.applied():
                np.testing.assert_array_equal(call(), before)

    def test_one_sample(self):
        """The linear and quadratic phases removed, the pulse is still centred on sample 40."""
        def found():
            power = abs(np.ravel(dechirping.remove_betans(np.exp(-((T / DT - 40)[:, None] ** 2) * (1 + 2j) / 450), 2, 4))) ** 2
            return np.sum(T / DT * power) / np.sum(power) - 40
        self.each("one-sample", found, 0, 1e-6, 0.99)

    # -------------------------------------------------------- compressors, stretchers
    START = np.exp(-(T**2) / 0.18)[:, None]
    GRATING = (1e-6, math.radians(35))
    TREACY = 2 * gs.grating_gdd(1.03e-6, 5e-3, *GRATING) * 1e24  # ps^2, double pass
    MARTINEZ = 2 * math.cos(math.asin(math.sin(GRATING[1]) - 1.03)) * TREACY  # a pair at 2 (l-f) cos(angle)

    def applied(self, out, k=24):
        return curvature(spectrum(out) * np.conj(spectrum(self.START)), k)

    def test_martinez_order(self):
        single = lambda: self.applied(pulse_compressors.pulse_compressor_single("Martinez", 0.105, self.GRATING[1], 1030, T, self.START, 1e-6, 0.1))
        self.each("martinez-order", single, self.MARTINEZ, 2e-3, None)

    def test_stretcher_gdd(self):
        for kind, distance, options, exact in (("Treacy-t", 5e-3, (), self.TREACY), ("Martinez", 0.105, (0.1, False), self.MARTINEZ)):
            with self.subTest(kind):
                announced = lambda: pulse_stretchers.pulse_stretcher_addAnomalousDispersion_single(
                    kind, distance, self.GRATING[1], 1030, T, self.START, 1e-6, *options)[1] * 1e-6  # fs^2 to ps^2
                self.each("stretcher-gdd", announced, exact, 1e-3, 1.5)

    def test_stretcher_options(self):
        """Both calls stop in the port; the phase applied is that of the closed form."""
        for kind, distance, options, exact in (("Treacy-t", 5e-3, (True,), self.TREACY), ("Martinez", 0.105, (0.1,), self.MARTINEZ)):
            def found():
                with contextlib.redirect_stdout(io.StringIO()):
                    out = pulse_stretchers.pulse_stretcher_addAnomalousDispersion_single(kind, distance, self.GRATING[1], 1030, T, self.START, 1e-6, *options)
                return self.applied(out[0])
            with self.subTest(kind):
                self.each("stretcher-options", found, exact, 2e-3, None)

    def test_grism_phase(self):
        """The derivative of the exact path through two detached grisms, 600 lines/mm, 40 degrees, 5 cm, double pass."""
        angle, period = math.radians(40), 1e-3 / 600
        start = np.exp(-(T**2) / 0.02)[:, None]
        w = 2 * np.pi * (F0 + np.arange(-N / 2, N / 2) / (N * DT))
        inside = np.flatnonzero(abs(spectrum(start)) ** 2 > np.max(abs(spectrum(start)) ** 2) / 1e4)
        ends = 2 * np.pi * gs.LIGHT / (w[inside[[0, -1]]] * 1e12)
        phase = lambda x: gs.grism_phase(x, 0.05, mp.mpf(angle), period, angle, gs.SILICA, 1030e-9, ends, True)
        exact = float(2 * gs_derivative(phase, 2 * mp.pi * F0 * 10**12, 2)) * 1e24
        gdd = lambda out: curvature(spectrum(out) * np.conj(spectrum(start)), 8)
        self.each("grism-phase", lambda: gdd(pulse_compressors.pulse_compressor_single("grism2", 0.05, angle, 1030, T, start, period, angle, "silica")), exact, 1e-4, 1.3)

        def searched():  # the search function, held at 5 cm
            with fixed.swap(pulse_compressor_search, _optimise=lambda *a: 0.05):
                return gdd(pulse_compressor_search.pulse_compressor("grism2", angle, 1030, T, start, period, angle, "silica", findpeaks=lambda *a, **k: ([1.0], [1.0], [1.0], [1.0]))[2])
        self.each("grism-phase", searched, exact, 1e-4, 1.3)

    # ---------------------------------------------------------------------- propagation
    @staticmethod
    def coupled(kappa, fields, dt, cs=1, n2=0.0, **gain):
        """Two degenerate modes over 1 m, coupled at the rate kappa (1/m)."""
        S = np.zeros((2,) * 4)
        S[0, 0, 0, 0] = S[1, 1, 1, 1] = 2e10
        fibre = {"betas": np.zeros((2, 2)), "SR": S, "n2": n2, "L0": 1.0, "material": "silica", **gain}
        sim = {"midx": np.array([[1.0, 2.0]]), "f0": F0, "save_period": 1.0, "dz": 0.05, "scalar": 1.0, "ellipticity": 0.0, "gpu_yes": 0.0, "include_Raman": 0.0,
               "gain_model": float(bool(gain)), "pulse_centering": 0.0, "progress_bar": 0.0, "MPA": {"M": 10.0, "n_tot_max": 20.0, "n_tot_min": 2.0, "tol": 1e-8},
               "cs": {"cs": float(cs), "model": 1.0}, "num_photon_noise_per_bin": 0.0,
               "rmc": {"model": 1.0, "matrices": np.repeat(1j * kappa * np.array([[0, 1], [1, 0]])[:, :, None], 20, axis=2)}}
        return propagation.GMMNLSE_propagate(fibre, {"fields": fields, "dt": dt}, sim, rand=np.random.default_rng(1).random)["fields"][:, :, -1]

    def test_scaled_transform(self):
        """Chirped pulse, no dispersion: the phase of each colour is n2 (2 pi/lambda) L P/A, whatever cs."""
        t = (np.arange(N) - N / 2) * 0.05
        A = math.sqrt(1000) * np.exp(-((t / 15) ** 2) * (1 + 200j) / 2)
        before = spectrum(A)
        share = abs(before) ** 2 / np.max(abs(before) ** 2)
        kept = share > 0.1

        def found():
            after = spectrum(self.coupled(0, np.stack([A, 1e-6 * A], 1), 0.05, 2, 2.3e-20)[:, 0])
            return np.polyfit(share[kept], np.unwrap(np.angle(after[kept] / before[kept])), 1)[0]
        self.each("scaled-transform", found, 2.3e-20 * 2 * np.pi / 1.03e-6 * 1000 / 50e-12, 0.01, 0.9)

    def test_coupled_gain(self):
        """Weak field: energy exp(g L), and sin^2(kappa L) of it in the second mode."""
        t = (np.arange(1024) - 512) * 0.05
        A = np.exp(-((t / 12) ** 8) / 2)

        def found():
            e = np.sum(abs(self.coupled(1, np.stack([A, 1e-6 * A], 1), 0.05, gain_coeff=1.0, gain_fwhm=400e-9, saturation_intensity=1e9)) ** 2, axis=0)
            return np.sum(e) / np.sum(A**2), e[1] / np.sum(e)
        self.each("coupled-gain", found, [math.e, math.sin(1) ** 2], 2e-3, None)

    def test_counter_pump(self):
        """Erbium, 6 m, 1 mW, 50 mW from the far end: Saleh's equation, where the direction of a wave does not matter without loss."""
        fibre, sim = run_erbium.cornell_settings(6.0, 1, 0.05, dt=1e4)
        off = np.zeros((16, 1))
        start = {"fields": np.full((16, 1), math.sqrt(1e-3), complex), "dt": 1e4, "Power": {"ASE": {"forward": off, "backward": off}}}

        def found():
            powers = []
            for rounds in (20, 21):
                gain = {**run_erbium.cornell_ions(0.0, 16, 1e4, counter=50e-3, ase=True), "tol": 1e-4, "max_iterations": rounds}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    powers.append(np.mean(abs(propagation.GMMNLSE_propagate(fibre, start, sim, gain)["fields"][:, 0, -1]) ** 2))
            return powers
        exact = run_erbium.exact(50e-3, 1e-3, 6.0)[1]
        self.each("counter-pump", found, exact, 0.03, 0.7)  # 120 steps, error proportional to the step

    def test_counter_pump_leaves_copumping(self):
        """Pump along the signal, ASE and a very weak field: the energy fluctuates with the drawn phases, and nothing is to be relaxed."""
        fibre, sim = run_erbium.cornell_settings(3.0, 1, 0.075)
        off = np.zeros((16, 1))
        start = {"fields": np.full((16, 1), 1e-9, complex), "dt": 1.0, "Power": {"ASE": {"forward": off, "backward": off}}}

        def powers():
            run_erbium.algorithm_noise._seed_octave_rng(1)
            gain = {**run_erbium.cornell_ions(0.2, 16, 1.0, ase=True), "max_iterations": 15}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                found = propagation.GMMNLSE_propagate(fibre, start, sim, gain)["Power"]
            return np.concatenate([np.ravel(found["ASE"]["forward"][..., -1]), np.ravel(found["ASE"]["backward"][..., 0]), np.ravel(found["pump"]["forward"])])
        before = powers()
        with fixed.corrections.applied(only={"counter-pump"}):
            np.testing.assert_array_equal(powers(), before)

    # ------------------------------------------------------------------- fibre building
    def test_central_mode(self):
        """Core of 5.8 um, NA 0.14, 1060 nm, an even number of wavelengths: area of the LP01 mode."""
        u, v = ms.lp_modes(2 * np.pi * 2.9 * 0.14 / 1.06)[0][2:]

        def found():
            with tempfile.TemporaryDirectory() as root:
                name = fibre_building.solve_for_modes(
                    Nf=2, Nx=120, spatial_window=24, use_fiber_collection=False, fiber_type="step", core_diameter=5.8, core_NA=0.14, fname_user_defined="test", root=root)["folder_name"]
                return fibre_building.calc_SRSK_tensors(1, 120, False, name, 1060e-9, root=root)["Aeff"] * 1e12
        self.each("central-mode", found, ms.effective_area(0, u, v) * 2.9**2, 0.01, 0.05)

    def test_central_file(self):
        def found():
            with tempfile.TemporaryDirectory() as root:
                folder = fibre_building._mode_folder(root, "test")
                folder.mkdir(parents=True)
                f = C * 1e-3 / 1.06 + np.array([-25, 0, 25])
                for x in np.round(C * 1e-3 / f * 1e4).astype(int):
                    savemat(folder / f"mode1wavelength{x}.mat", {"neff": 1.45})
                fibre_building.delete_modeprofiles(1, "test", 3, 1060e-9, 50, root=root)
                return (folder / "mode1wavelength10600.mat").exists(), len(list(folder.iterdir()))
        self.each("central-file", found, [1, 1], 1e-12, 0.9)

    # ----------------------------------------------------------------------- Judd-Ofelt
    H, E2, LIGHT = 6.62607015e-27, 4.80320471e-10**2, 2.99792458e10  # cgs

    @staticmethod
    def silica(um):
        return np.sqrt(gs.refractive_index(um * 1e-6, gs.SILICA) ** 2)

    def fit(self, bands, um, rows, ion):
        """Parameters, their standard errors (1e-20 cm^2) and the last lifetime (ms)."""
        with tempfile.TemporaryDirectory() as folder:
            omega = judd_ofelt_fit.JOFA(len(rows), 0, 0.0, rows, bands, um, ion, "SIO2", data_folder=TABLES, output_folder=folder)[0]
            lines = (Path(folder) / "output.txt").read_text().splitlines()
        after = lambda text: next(i for i, line in enumerate(lines) if text in line)
        errors = [float(x) for x in re.findall(r"\d+\.\d+", lines[after("Standard Error") + 1])]
        return np.ravel(omega), errors, float(lines[after("S(Theo") + len(rows)].split()[-1])

    @unittest.skipUnless(TABLES.is_dir(), "the tables of MMTools are not here")
    def test_judd_ofelt(self):
        """Bands computed from Omega = 6, 2, 1.5 must give it back, and the rate of the last level."""
        omega = np.array([6, 2, 1.5])
        for ion, file, ground, emitting, rows, um in ((1.0, "thulium", 6, 4, [8, 10, 11, 12], [0.66886, 0.78031, 1.17365, 1.68352]),
                                                      (2.0, "erbium", 7.5, 6.5, [15, 17, 18, 19, 20], [0.522, 0.653, 0.8, 0.978, 1.53])):
            with self.subTest(file):
                um, U = np.array(um), loadmat(TABLES / f"{file}.mat")["raree"][np.array(rows) - 1]
                n, S = self.silica(um), U @ omega * 1e-20
                bands = 8 * np.pi**3 * self.E2 * um * 1e-4 / (3 * self.H * self.LIGHT * (2 * ground + 1)) * (n**2 + 2) ** 2 / (9 * n) * S
                rate = 64 * np.pi**4 * self.E2 / (3 * self.H * (2 * emitting + 1) * (um[-1] * 1e-4) ** 3) * n[-1] * (n[-1] ** 2 + 2) ** 2 / 9 * S[-1]

                def found():
                    parameters, _, life = self.fit(bands * 1e27, um, rows, ion)
                    return *parameters, life
                self.each("judd-ofelt", found, [*omega, 1e3 / rate], 0.005, 0.3)

    @unittest.skipUnless(TABLES.is_dir(), "the tables of MMTools are not here")
    def test_fit_errors(self):
        """Standard errors of a least-squares fit of 3 parameters to 4 bands, those of the shipped example, times 1000 for the decimals printed."""
        rows, um, bands = [8, 10, 11, 12], np.array([0.66886, 0.78031, 1.17365, 1.68352]), 1e3 * np.array([10.3175, 19.859, 22.7925, 75.5898])
        U, n = loadmat(TABLES / "thulium.mat")["raree"][np.array(rows) - 1], self.silica(um)
        exact = {}
        for degeneracy in (13, 9):  # 2J+1 of the ground level, and what the port takes
            S = 3 * self.H * self.LIGHT * degeneracy / (8 * np.pi**3 * self.E2) * 9 * n / (n**2 + 2) ** 2 * bands * 1e-7 / (um * 1e-4)
            miss = S - U @ np.linalg.lstsq(U, S, rcond=None)[0]
            exact[degeneracy] = np.sqrt(miss @ miss / (4 - 3) * np.diag(np.linalg.inv(U.T @ U)))
        found = lambda: self.fit(bands, um, rows, 1.0)[1]
        for options, degeneracy in (({}, 13), ({"only": {"fit-errors"}}, 9)):
            with self.subTest(options), fixed.corrections.applied(**options):
                np.testing.assert_allclose(found(), exact[degeneracy], rtol=0.005)
        with fixed.corrections.applied(without={"fit-errors"}):
            self.assertTrue(np.all(np.array(found()) < 0.3 * exact[13]))
        self.assertTrue(np.all(np.array(found()) < 0.3 * exact[13]))


def gs_derivative(f, x, order):
    """mpmath, 40 digits."""
    with mp.workdps(40):
        return mp.diff(f, mp.mpf(x), order)


if __name__ == "__main__":
    unittest.main()
