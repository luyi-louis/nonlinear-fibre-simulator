"""Exact solutions of rare-earth amplifiers, as in the lecture courses.

No simulator is imported here and nothing is solved step by step: every
function is a formula, or one equation in one unknown.

Sources   [C] T. Chartier, "Amplification optique et propagation non linéaire", ENSSAT 2018, chapter 2
          [P] C. Peucheret, "Optical amplification", ENSSAT
          [S] A. A. M. Saleh et al., IEEE Photon. Technol. Lett. 2, 714 (1990)
          [F] L. M. Frantz and J. S. Nodvik, J. Appl. Phys. 34, 2346 (1963)
Units     s, m, W.
Words     absorption = overlap x density x absorption section (1/m), the loss of an unpumped fibre
          emission   = overlap x density x emission section (1/m), the gain of a fully excited fibre
          The course has emission = 0 for the pump at 980 nm and emission = absorption = gs0 for the signal.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import wrightomega

LIGHT = 299792458.0  # m/s
PLANCK = 6.62607015e-34  # J s

# [C] table 2.1, in SI units
COURSE = dict(
    pump_section=1e-24, signal_section=6e-25, density=2e24, pump_wavelength=980e-9, signal_wavelength=1550e-9, lifetime=10e-3, area=50e-12
)


def photon(wavelength):
    return PLANCK * LIGHT / wavelength


# ------------------------------------------------------------ parameters, [C] table 2.2
def absorption(density, section, overlap=1.0):
    return overlap * density * section  # alpha_p0 and gs0 of [C] 2.33, with the overlap of [P] p. 12


def pump_saturation(wavelength, area, lifetime, section):
    return photon(wavelength) * area / (lifetime * section)  # [C] 2.31; ``section`` = absorption + emission


def signal_saturation(wavelength, area, lifetime, section):
    return photon(wavelength) * area / (2 * lifetime * section)  # [C] 2.31, equal sections


def decibels(per_metre):
    return 10 / np.log(10) * per_metre  # 1/m to dB/m


# ----------------------------------------------------------- populations at rest
def excited_fraction(pump, signal):
    """N2/Nt from pump = Pp/Pp_sat and signal = Ps/Ps_sat: [C] 2.30 and 2.31, short-lived level 3."""
    return (pump + signal / 2) / (1 + pump + signal)


def three_level_fractions(pump_rate, signal_rate, upper_lifetime, lifetime):
    """N1, N2, N3 over Nt from [C] 2.24 to 2.26 at rest, level 3 of any lifetime.

    Rates in 1/s.  The pump does not empty level 3: its term N3 Ip is dropped.
    """
    n1 = 1.0
    n2 = (signal_rate + pump_rate) / (signal_rate + 1 / lifetime)
    n3 = pump_rate * upper_lifetime
    return np.array([n1, n2, n3]) / (n1 + n2 + n3)


# --------------------------------------------------- a pump alone, then a weak signal
def pump_alone(z, pump0, saturation, pump_absorption):
    """Exact solution of [C] 2.36, dP/dz = -alpha P/(1 + P/Psat): x + ln x falls as a straight line.

    x = P/Psat, and wrightomega solves x + ln x = c.  Limits: [C] 2.38 and 2.40.
    """
    x0 = np.asarray(pump0, dtype=float) / saturation
    return saturation * wrightomega(x0 + np.log(x0) - pump_absorption * np.asarray(z, dtype=float))


def weak_signal_log_gain(z, pump0, pump_z, saturation, pump_absorption, gain0):
    """ln(Ps(z)/Ps(0)), exact solution of [C] 2.41 and 2.42: each lost pump photon counts."""
    return 2 * gain0 / pump_absorption * (pump0 - pump_z) / saturation - gain0 * z


def weak_signal_log_gain_course(z, pump0, saturation, pump_absorption, gain0):
    """[C] 2.44, for a pump far above saturation."""
    ratio = pump0 / saturation
    return gain0 * z + 2 * gain0 / pump_absorption * np.log((1 + ratio - pump_absorption * z) / (1 + ratio))


def best_length(pump0, saturation, pump_absorption, transparency=None):
    """Length where the pump has fallen to the transparency power: the maxima of [C] fig. 2.8."""
    x0, x = pump0 / saturation, (saturation if transparency is None else transparency) / saturation
    return (x0 - x + np.log(x0 / x)) / pump_absorption


# --------------------------------------- any waves, any powers, no spontaneous emission
def ion_scale(wavelength, density, doped_area, lifetime):
    """h nu N A/tau (W/m): power that one metre of fully excited fibre loses as fluorescence."""
    return photon(wavelength) * density * doped_area / lifetime


def two_level_output(power, scale, absorbed, emitted, length):
    """Output powers of any set of waves, pump and signals alike, and the metres of excited ions.

    [P] p. 11 and 12 without background loss, or [C] 2.34 and 2.35.  In steady
    state each photon lost by the light is one ion falling by fluorescence, so
    y = integral of N2/N = sum of (P(0) - P(L))/scale, and each wave ends at
    P(L) = P(0) exp((absorbed + emitted) y - absorbed L) [S].
    The equation in y has one root between 0 and L.
    """
    power, scale, absorbed, emitted = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (power, scale, absorbed, emitted)))
    log_gain = lambda y: (absorbed + emitted) * y - absorbed * length
    y = brentq(lambda y: np.sum(-power / scale * np.expm1(log_gain(y))) - y, 0, length, xtol=1e-15 * length, rtol=4e-16 * 4) if length else 0.0
    return power * np.exp(log_gain(y)), y


def transparency_pump(scale, pump_absorption, pump_emission, signal_absorption, signal_emission):
    """Local pump power that makes a weak signal neither grow nor fade; Pp_sat in [C] 2.32."""
    return scale * signal_absorption / (pump_absorption * signal_emission - signal_absorption * pump_emission)


def pump_for_gain(log_gain, length, scale, pump_absorption, pump_emission, signal_absorption, signal_emission):
    """Input pump that gives a weak signal the gain exp(log_gain): [C] fig. 2.9 read the other way."""
    y = (log_gain + signal_absorption * length) / (signal_absorption + signal_emission)
    return -scale * y / np.expm1((pump_absorption + pump_emission) * y - pump_absorption * length)


def quantum_limit(pump_wavelength, signal_wavelength):
    return pump_wavelength / signal_wavelength  # [C] p. 19 and fig. 2.11: one signal photon per pump photon


# --------------------------------------------- gain that sees only the total energy
def saturated_energy(z, energy0, saturation, gain):
    """Exact solution of dE/dz = g E/(1 + E/Esat), flat gain: [C] 2.36 with the sign of a gain."""
    x0 = energy0 / saturation
    return saturation * wrightomega(x0 + np.log(x0) + gain * np.asarray(z, dtype=float))


def saturated_spectrum(energies, gains, saturation, length):
    """Same with a gain per frequency: dE_k/dz = g_k E_k/(1 + sum(E)/Esat), any spectrum.

    With s = integral of dz/(1 + E/Esat), E_k = E_k(0) exp(g_k s) and
    z = s + sum of E_k(0) (exp(g_k s) - 1)/(g_k Esat): one equation in s.
    """
    energies, gains = np.asarray(energies, dtype=float), np.asarray(gains, dtype=float)
    small = np.where(gains == 0, 1.0, gains)

    def distance(s):
        return s + np.sum(energies * np.where(gains == 0, s, np.expm1(gains * s) / small)) / saturation

    s = brentq(lambda s: distance(s) - length, 0, length, xtol=1e-15 * length, rtol=4e-16 * 4)
    return energies * np.exp(gains * s)


def gaussian_gain(offset, centre_wavelength, gain, fwhm_wavelength):
    """Power gain g exp(-W^2/w0^2) of full width ``fwhm_wavelength`` (m); offset W in rad/s."""
    fwhm = 2 * np.pi * LIGHT * fwhm_wavelength / centre_wavelength**2
    return gain * np.exp(-4 * np.log(2) * offset**2 / fwhm**2)


def pulse_saturation_energy(wavelength, area, lifetime, section, period):
    """Pulse energy whose average power is the saturation power."""
    return pump_saturation(wavelength, area, lifetime, section) * period


def gain_along_the_pulse(energy_before, saturation, gain):
    """Power gain seen after ``energy_before`` has entered, flat spectrum, ions slower than the pulse [F].

    ``gain`` is that of the leading edge; dP/dz = g exp(-U/Esat) P with U the energy already past.
    """
    return 1 / (1 - (1 - 1 / gain) * np.exp(-np.asarray(energy_before) / saturation))


# --------------------------------------------------------------- spontaneous emission
def inversion_factor(excited, absorbed, emitted):
    return emitted * excited / (emitted * excited - absorbed * (1 - excited))  # n_sp, [P] p. 23; [C] 2.61 if equal


def spontaneous_photons(excited, absorbed, emitted, length):
    """n_sp (G - 1): photons per mode and per polarisation, same inversion all along: [C] 2.60, [P] p. 23."""
    net = emitted * excited - absorbed * (1 - excited)
    return emitted * excited * length if net == 0 else inversion_factor(excited, absorbed, emitted) * np.expm1(net * length)


def noise_figure(gain, inversion):
    return 2 * inversion * (1 - 1 / gain) + 1 / gain  # [P] p. 46


# ------------------------------------------------------- what a first-order step costs
def euler_pump_error(z, step, pump0, saturation, pump_absorption):
    """Code minus exact when [C] 2.36 is advanced by P + f(P) step: -(step/2) f ln(f/f0), then O(step^2)."""
    slope = lambda p: -pump_absorption * p / (1 + p / saturation)
    now = slope(pump_alone(z, pump0, saturation, pump_absorption))
    return -step / 2 * now * np.log(now / slope(pump0))


# ------------------------------------------------------------- light and doped core
def gaussian_overlap(core_radius, mode_radius):
    """Share of the power of a Gaussian mode exp(-2 r^2/w^2) that crosses the doped core."""
    return -np.expm1(-2 * core_radius**2 / mode_radius**2)
