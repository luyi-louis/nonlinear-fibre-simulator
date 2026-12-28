"""Do the formulas of course_solutions.py satisfy the equations of the courses?

Dispersion, self-phase modulation, solitons, the two Raman waves and the two
Brillouin waves are put back into their differential equation with 40-digit
numbers and must cancel it to 20 digits.  The others are compared with a
quadrature or a step-by-step integration, to the precision written in each
test.  No simulator.
The printed formulas that read differently here go through the same sieve and
must be rejected: that is also the proof that the sieve sees something.
"""

import math
import unittest

import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp

from tests.theory import course_solutions as cs

mp.mp.dps = 40
POINTS = [(mp.mpf(t), mp.mpf(z)) for t in ("-1.7", "-0.4", "0.3", "1.1") for z in ("0.35", "1.2")]
T0, B2, G = mp.mpf("1.3"), mp.mpf("-0.8"), mp.mpf("0.7")


def misfit(field, beta2=0, gamma=0, alpha=0):
    """Largest relative remainder of dA/dz = -alpha A/2 + i beta2 A_tt/2 - i gamma |A|^2 A ([C] 3.30)."""
    worst = 0
    for t, z in POINTS:
        a = field(t, z)
        left = mp.diff(lambda s: field(t, s), z)
        right = -alpha * a / 2 + 1j * beta2 / 2 * mp.diff(lambda s: field(s, z), t, 2) - 1j * gamma * abs(a) ** 2 * a
        worst = max(worst, abs(left - right) / (abs(left) + abs(right)))
    return float(worst)


def rate_misfit(solution, rates, distances=("0.2", "0.9", "2.5")):
    """Same for a set of powers: d(powers)/dz against rates(powers)."""
    worst = 0
    for z in map(mp.mpf, distances):
        powers = solution(z)
        for k, wanted in enumerate(rates(*powers)):
            found = mp.diff(lambda s: solution(s)[k], z)
            worst = max(worst, abs(found - wanted) / (abs(found) + abs(wanted)))
    return float(worst)


class FieldsAgainstThePropagationEquation(unittest.TestCase):
    def test_dispersion_alone(self):
        for chirp in (0, 2, -2):
            field = lambda t, z: cs.gaussian_dispersed(t, T0, mp.mpf(3), B2, z, chirp)
            self.assertLess(misfit(field, beta2=B2), 1e-20)
            self.assertLess(abs(field(mp.mpf(1), mp.mpf(0)) - cs.gaussian(mp.mpf(1), T0, mp.mpf(3), chirp)), 1e-30)

    def test_self_phase_modulation_alone(self):
        start = lambda t: cs.gaussian(t, T0, mp.mpf(3), 1)
        for alpha in (0, mp.mpf("0.4")):
            field = lambda t, z: cs.self_phase_modulation(start(t), G, z, alpha)
            self.assertLess(misfit(field, gamma=G, alpha=alpha), 1e-20)

    def test_solitons(self):
        for order in (1, 2):
            field = lambda t, z: cs.soliton(t, T0, B2, G, z, order)
            self.assertLess(misfit(field, beta2=B2, gamma=G), 1e-20)
            launched = order * mp.sqrt(cs.soliton_power(1, B2, G, T0)) / mp.cosh(mp.mpf(1) / T0)
            self.assertLess(abs(field(mp.mpf(1), mp.mpf(0)) - launched), 1e-30)

    def test_third_order_dispersion(self):
        """The Airy form against its own Fourier integral, by plain quadrature."""
        t0, beta3, z = 1.0, 0.9, 3.0
        for t in (-1.5, 0.0, 1.0, 3.0):
            wanted = quad(lambda w: t0 * math.exp(-((w * t0) ** 2) / 2) / math.sqrt(2 * math.pi) * math.cos(w * t - beta3 * z * w**3 / 6), -12, 12, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
            self.assertLess(abs(cs.gaussian_third_order(t, t0, 1.0, beta3, z) - wanted), 1e-11)

    def test_largest_chirp_of_spm(self):
        """[C] 3.56: the steepest slope of the phase of a Gaussian, 0.858 phi_max / t0."""
        t = np.linspace(-3, 3, 200001)
        found = np.max(np.gradient(-5 * np.exp(-(t**2)), t))
        self.assertAlmostEqual(cs.largest_spm_chirp(5, 1.0) / found, 1, 8)

    def test_spm_spectrum(self):
        for phi in (np.pi / 2, 3.5 * np.pi):
            for w in (0.0, 1.3, 4.0):
                real, imag = (quad(lambda t: part(np.exp(-t * t / 2 - 1j * phi * np.exp(-t * t) - 1j * w * t)), -9, 9, limit=400, epsabs=1e-12)[0] for part in (np.real, np.imag))
                self.assertLess(abs(cs.spm_spectrum(w, 1.0, phi) - (real + 1j * imag)), 1e-9)


def lines_of_the_full_equation(weak, offset, z, power, gamma, beta2, beta3, delayed, carrier):
    """Lines -W and +W of a wave obeying the whole equation: Kerr, delayed response, self-steepening, beta2, beta3.

    Sixteen points of one period 2 pi/W, eighth-order Runge-Kutta; nothing is linearised.
    """
    w = offset * np.fft.fftfreq(16, 1 / 16)
    turn = -1j * (beta2 * w**2 / 2 + beta3 * w**3 / 6)
    response = np.array([delayed(v) for v in w])

    def rates(s, a):
        field = np.fft.ifft(a)
        driven = field * np.fft.ifft(response * np.fft.fft(abs(field) ** 2))
        return turn * a - 1j * gamma * (1 + w / carrier) * np.fft.fft(driven)

    start = np.zeros(16, dtype=complex)
    start[0], start[1], start[-1] = math.sqrt(power), weak[0], weak[1]
    done = solve_ivp(rates, (0, z), 16 * start, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1] / 16
    return done[1] * np.exp(1j * gamma * power * z), np.conj(done[-1] * np.exp(1j * gamma * power * z))


class WeakWavesBesideAPump(unittest.TestCase):
    """The 2 x 2 matrix against the whole equation, weak waves at 1e-4 of the pump."""

    def test_matrix(self):
        power, gamma, z, offset = 1.7, 0.9, 0.8, 1.3
        for beta2, beta3, fraction, carrier in ((-1.1, 0, 0, np.inf), (0.4, 0.7, 0, np.inf), (0.4, 0, 0.25, np.inf), (-1.1, 0.7, 0.25, 9.0)):
            delayed = lambda w: 1 + fraction * (cs.raman_response(w, 0.5, 1.4) - 1)
            up, down = 1e-4 * (0.8 + 0.3j), 1e-4 * (-0.2 + 0.6j)
            found = np.array(lines_of_the_full_equation((up, np.conj(down)), offset, z, power, gamma, beta2, beta3, delayed, carrier))
            matrix = cs.weak_sidebands(offset, z, power, gamma, beta2, beta3, delayed(offset) - 1, carrier)
            with self.subTest(beta3=beta3, fraction=fraction, carrier=carrier):
                self.assertLess(np.max(abs(found - matrix @ np.array([up, down]))) / 1e-4, 3e-7)

    def test_silica_responses(self):
        """Closed transforms against the quadrature of h(t); both responses have unit area."""
        tau1, tau2, tau = 12.2, 32.0, 96.0
        fast = lambda t: (tau1**2 + tau2**2) / (tau1 * tau2**2) * math.exp(-t / tau2) * math.sin(t / tau1)
        slow = lambda t: (2 * tau - t) / tau**2 * math.exp(-t / tau)
        for closed, h in ((lambda w: cs.raman_response(w, tau1, tau2), fast), (lambda w: cs.boson_response(w, tau), slow)):
            for w in (0.0, 0.03, 0.083, 0.15):
                real = quad(lambda t: h(t) * math.cos(w * t), 0, 3000, limit=2000, epsabs=1e-12)[0]
                imag = -quad(lambda t: h(t) * math.sin(w * t), 0, 3000, limit=2000, epsabs=1e-12)[0]
                self.assertLess(abs(closed(w) - (real + 1j * imag)), 1e-8)

    def test_raman_alone_only_turns_the_phase(self):
        """Without dispersion |A|^2 is frozen, hence the delayed power too: the rate is a constant."""
        t = np.linspace(-4, 4, 65)
        start = np.exp(-(t**2) / 2 + 0.4j * t)
        after = lambda z: cs.raman_only(start, 0.3 * np.roll(abs(start) ** 2, 3), 0.9, z, 0.25)
        slope = (after(0.7 + 1e-5) - after(0.7 - 1e-5)) / 2e-5
        wanted = -0.9j * after(0.7) * (0.75 * abs(after(0.7)) ** 2 + 0.25 * 0.3 * np.roll(abs(after(0.7)) ** 2, 3))
        self.assertLess(np.max(abs(slope - wanted)), 1e-9)


class WhereAPrintedFormulaReadsDifferently(unittest.TestCase):
    """The printed form is rejected, the corrected one is accepted by the tests above."""

    def test_signs_of_3_67(self):
        """-i beta2/2 on the left with +i gamma on the right is a fibre of the opposite dispersion."""
        soliton = lambda t, z: cs.soliton(t, T0, B2, G, z)
        self.assertGreater(misfit(lambda t, z: mp.conj(soliton(t, z)), beta2=B2, gamma=-G), 0.1)
        self.assertLess(misfit(lambda t, z: mp.conj(soliton(t, z)), beta2=-B2, gamma=-G), 1e-20)

    def test_sign_of_the_frequency_of_peucheret_76(self):
        """With beta2 > 0 the frequency rises across the pulse, as its slide 78 draws."""
        rises = mp.diff(lambda s: mp.arg(cs.gaussian_dispersed(s, T0, mp.mpf(1), -B2, mp.mpf("1.5"))), mp.mpf("0.6"))
        self.assertGreater(rises, 0)

    def test_sign_under_the_root_of_3_45(self):
        printed = lambda t, z: T0 / mp.sqrt(T0**2 - 1j * B2 * z) * mp.exp(-(t**2) / (2 * (T0**2 + 1j * B2 * z)))
        self.assertGreater(misfit(printed, beta2=B2), 0.1)

    def test_factor_two_of_3_50(self):
        t, z = mp.mpf("0.6"), mp.mpf("1.5")
        phase = lambda s: mp.arg(cs.gaussian_dispersed(s, T0, mp.mpf(1), B2, z))
        found = mp.diff(phase, t)
        self.assertLess(abs(found / cs.dispersion_chirp(t, T0, B2, z) - 1), 1e-20)  # hence printed / true = 2

    def test_phase_sign_of_3_57(self):
        printed = lambda t, z: mp.conj(cs.soliton(t, T0, B2, G, z))
        self.assertGreater(misfit(printed, beta2=B2, gamma=G), 0.1)

    def test_second_raman_gain_of_4_4(self):
        """With g_R twice, as printed, photons are no longer conserved."""
        gain, ratio = mp.mpf("0.9"), mp.mpf("1.07")
        solution = lambda z: cs.raman_two_waves(z, mp.mpf(5), mp.mpf("0.1"), gain, ratio, 0)
        printed = lambda p, s: (-ratio * gain**2 * p * s, gain * p * s)
        self.assertGreater(rate_misfit(solution, printed), 0.02)

    def test_sign_of_the_nonlinear_mismatch_of_3_97(self):
        """beta2 W^2 + gamma 2 P1 agrees with the coupled waves; the printed minus does not."""
        p1, gamma, z, offset, beta2 = 1.0, 0.8, 1.0, 1.0, -2.5
        true = four_waves(p1, 1e-9, gamma, beta2 * offset**2, 0, z)[2]
        self.assertLess(abs(cs.idler_power(p1, 1e-9, gamma, offset, beta2, z) / true - 1), 1e-6)
        half = lambda sign: (beta2 * offset**2 + sign * 2 * gamma * p1) * z / 2
        sinc = lambda sign: 1e-9 * (gamma * p1 * z * math.sin(half(sign)) / half(sign)) ** 2
        self.assertLess(abs(sinc(+1) / true - 1), 0.25)  # 3.101 is an approximation
        self.assertGreater(abs(sinc(-1) / true - 1), 0.5)


def four_waves(p1, p2, gamma, delta_beta, alpha, z):
    """[C] 3.91 to 3.93 integrated step by step, with the Kerr sign of [C] 3.30."""

    def rates(s, a):
        a1, a2, a3 = a
        q = abs(a) ** 2
        turn = np.exp(1j * delta_beta * s)
        mix = np.array([2 * a3 * a2 * np.conj(a1) * np.conj(turn), a1**2 * np.conj(a3) * turn, a1**2 * np.conj(a2) * turn])
        return -alpha / 2 * a - 1j * gamma * ((2 * q.sum() - q) * a + mix)

    start = np.array([math.sqrt(p1), math.sqrt(p2), 0], dtype=complex)
    done = solve_ivp(rates, (0, z), start, method="DOP853", rtol=1e-12, atol=1e-18)
    return abs(done.y[:, -1]) ** 2


class PowersAgainstTheirRateEquations(unittest.TestCase):
    def test_raman_with_depletion_and_loss(self):
        gain, ratio, alpha = mp.mpf("0.9"), mp.mpf("1.07"), mp.mpf("0.2")
        solution = lambda z: cs.raman_two_waves(z, mp.mpf(5), mp.mpf("0.01"), gain, ratio, alpha)
        rates = lambda p, s: (-ratio * gain * p * s - alpha * p, gain * p * s - alpha * s)
        self.assertLess(rate_misfit(solution, rates), 1e-20)

    def test_raman_without_depletion(self):
        """[C] 4.7 and 4.9 are the limit of a small Stokes wave."""
        exact = cs.raman_two_waves(2.0, 5.0, 1e-12, 0.9, 1.07, 0.2)
        for full, simple in zip(exact, cs.raman_undepleted(2.0, 5.0, 1e-12, 0.9, 0.2)):
            self.assertLess(abs(simple / full - 1), 1e-8)

    def test_brillouin_with_depletion(self):
        gain = mp.mpf("1.4")
        solution = lambda z: cs.brillouin_two_waves(z, mp.mpf(2), mp.mpf("1.2"), gain)
        rates = lambda p, s: (-gain * p * s, -gain * p * s)
        self.assertLess(rate_misfit(solution, rates), 1e-20)

    def test_brillouin_reflection_from_a_seed(self):
        reflected = cs.brillouin_reflected(2.0, 1e-4, 1.4, 3.0)
        self.assertAlmostEqual(cs.brillouin_two_waves(3.0, 2.0, reflected, 1.4)[1] / 1e-4, 1, 9)
        self.assertLess(abs(cs.brillouin_reflected(0.1, 1e-9, 1.4, 3.0) / cs.brillouin_undepleted(0.1, 1e-9, 1.4, 0, 3.0) - 1), 1e-6)

    def test_erbium_pump_and_weak_signal(self):
        """[C] 2.41 and 2.42 with the values of table 2.2, 50 mW of pump."""
        rates = lambda z, y: (-2 * y[0] / (1 + y[0]), 1.2 * (y[0] - 1) / (1 + y[0]))
        done = solve_ivp(rates, (0, 30), (50, 0), method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
        for z in (1.0, 10.0, 25.0, 30.0):
            pump, log_gain = done.sol(z)
            exact = cs.erbium_pump_alone(z, 50, 1, 2)
            self.assertLess(abs(exact / pump - 1), 1e-7)
            self.assertLess(abs(cs.erbium_small_signal_gain(50, exact, 1, 2, 1.2) - log_gain), 1e-7)

    def test_idler_with_loss(self):
        for mismatch in (0.0, 2.0, 9.0):
            found = four_waves(1.0, 1e-8, 1e-4, mismatch, 0.5, 2.0)[2]
            self.assertLess(abs(cs.idler_power_with_loss(1.0, 1e-8, 1e-4, mismatch, 0.5, 2.0) / found - 1), 2e-3)

    def test_two_forms_of_four_wave_mixing(self):
        for beta2 in (-3.0, -0.5, 0.4):
            matrix = cs.weak_sidebands(1.3, 2.0, 1.1, 0.8, beta2)
            self.assertAlmostEqual(abs(matrix[1, 0]) ** 2 / cs.idler_power(1.1, 1.0, 0.8, 1.3, beta2, 2.0), 1, 10)


class NumbersToCheckWithAPocketCalculator(unittest.TestCase):
    """Values printed in the courses."""

    def near(self, value, printed, relative):
        self.assertLess(abs(value / printed - 1), relative, f"{value} against {printed}")

    def test_standard_fibre(self):
        beta2 = cs.beta2_from_d(17e-6, 1550e-9)
        self.near(beta2, -21.7e-27, 2e-3)  # -21.7 ps^2/km, [C] p. 32
        self.near(cs.loss_per_metre(0.2), 4.6e-5, 2e-3)  # [C] p. 32
        self.near(cs.dispersion_length(10e-12 / 1.665, -21.7e-27), 1665, 2e-3)  # [C] fig. 3.2
        self.near(2 * np.pi * 2.35e-20 / (1550e-9 * 80e-12), 1.2e-3, 1e-2)  # gamma, [C] p. 32

    def test_gaussian_pulse(self):
        self.near(2 * math.sqrt(math.log(2)), 1.665, 1e-3)  # [C] 3.44
        self.near(2 * math.log(2) / math.pi / 10e-12, 44e9, 5e-3)  # [C] fig. A.2
        self.near(2 * math.log(2) / math.pi * math.sqrt(17) / 10e-12, 181e9, 7e-3)  # [C] fig. A.3

    def test_four_wave_mixing(self):
        d = 0.179e-27 * 2 * np.pi * cs.LIGHT / 1550e-9**2
        self.near(cs.first_idler_null(d, 10e3, 1550e-9), 2.37e-9, 1e-2)  # read on [C] fig. 3.22

    def test_thresholds(self):
        self.near(cs.critical_power(16, 6.5e-14, 50e-12, 20e3), 0.6, 0.03)  # Raman, about 600 mW, [C] p. 62
        self.near(cs.critical_power(21, 5e-11, 50e-12, 20e3), 1e-3, 0.06)  # Brillouin, 1 mW, [C] p. 64
        self.near(cs.brillouin_shift(1.45, 5960, 1550e-9), 11e9, 0.02)  # 11 GHz, [C] p. 63
        self.near(2 * np.pi * 5960 / 1550e-9, 24.16e9, 1e-3)  # 4.16 as printed, twice the 11 GHz of its own text

    def test_erbium(self):
        photon = lambda wavelength: cs.PLANCK * cs.LIGHT / wavelength
        self.near(photon(980e-9) / (10e-3 * 1e-24) * 50e-12, 1e-3, 0.02)  # pump saturation, [C] table 2.2
        self.near(photon(1550e-9) / (2 * 10e-3 * 6e-25) * 50e-12, 0.5e-3, 0.08)


if __name__ == "__main__":
    unittest.main()
