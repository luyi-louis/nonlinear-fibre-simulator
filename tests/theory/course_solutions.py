"""Exact solutions of one-effect fibre propagation, as in the lecture courses.

No simulator is imported here and nothing is solved step by step: every
function is a formula that can be checked with a pocket calculator.

Sources   [C] T. Chartier, "Amplification optique et propagation non linéaire", ENSSAT 2018
          [P] C. Peucheret, "Linear Propagation in Optical Fibres", ENSSAT
          [J] M. Joffre, "Optique non linéaire en régimes continu et femtoseconde", 2014
Carrier   exp(+i w0 t), as in [C] and [P]:
          dA/dz = -(alpha/2) A + i (beta2/2) d2A/dt2 + (beta3/6) d3A/dt3 - i gamma |A|^2 A
Units     any consistent set; the tests use s, m, W.
Numbers   floats, arrays, or mpmath numbers (for the proofs to 25 digits).
"""

import mpmath
import numpy as np
from scipy.linalg import expm
from scipy.special import airye, lambertw

LIGHT = 299792458.0  # m/s
PLANCK = 6.62607015e-34  # J s


def _m(x):
    """The maths library that suits the argument: mpmath for its numbers, else NumPy."""
    return mpmath if isinstance(x, (mpmath.mpf, mpmath.mpc)) else np


# --------------------------------------------------------------- lengths
def dispersion_length(t0, beta2):
    return t0**2 / abs(beta2)  # [C] 3.35


def effective_length(alpha, z):
    return z if alpha == 0 else (1 - _m(z).exp(-alpha * z)) / alpha  # [C] 3.54


def loss_per_metre(db_per_km):
    return db_per_km * np.log(10) / 10 / 1000  # 0.2 dB/km -> 4.6e-5 /m, [C] p. 32


def beta2_from_d(d, wavelength):
    return -(wavelength**2) * d / (2 * np.pi * LIGHT)  # [P] p. 88, D in s/m^2


# -------------------------------------------------- chromatic dispersion alone
def gaussian(t, t0, p0, chirp=0):
    return _m(t).sqrt(p0) * _m(t).exp(-(1 - 1j * chirp) * t**2 / (2 * t0**2))  # [P] p. 84


def gaussian_dispersed(t, t0, p0, beta2, z, chirp=0):
    """[P] p. 71, [C] 3.45 with its first sign put right; a chirp only makes the initial t0^2 complex."""
    q = t0**2 / (1 - 1j * chirp)
    after = q + 1j * beta2 * z
    return _m(t).sqrt(p0) * _m(t).sqrt(q / after) * _m(t).exp(-(t**2) / (2 * after))


def width_factor(s, chirp=0):
    """T(z)/T(0) for s = beta2 z / t0^2, sign included: [C] 3.46, [P] p. 86."""
    return _m(s).sqrt((1 + chirp * s) ** 2 + s**2)


def dispersion_chirp(t, t0, beta2, z):
    """Instantaneous frequency offset (rad/s) of an initially chirp-free Gaussian: [C] 3.50 without its factor 2."""
    s = beta2 * z / t0**2
    return s / (1 + s**2) * t / t0**2


def rms_after_dispersion(rms_t, rms_w, beta2, z):
    """Any chirp-free pulse, whatever its shape: [J] 1.48."""
    return np.sqrt(rms_t**2 + (beta2 * z * rms_w) ** 2)


def rms_factor_third_order(rms0, beta2, beta3, z, chirp=0):
    """Gaussian under beta2 and beta3: [P] p. 91."""
    return np.sqrt(
        (1 + chirp * beta2 * z / (2 * rms0**2)) ** 2
        + (beta2 * z / (2 * rms0**2)) ** 2
        + (1 + chirp**2) ** 2 / 8 * (beta3 * z / (2 * rms0**3)) ** 2
    )


def gaussian_third_order(t, t0, p0, beta3, z):
    """Gaussian under beta3 alone, the oscillating tail of [P] p. 90 (an Airy function)."""
    b = beta3 * z / 2
    root = np.sign(b) * abs(b) ** (1 / 3)
    a = t0**2 / 2
    x = (a**2 / b + 0j - t) / root
    exponent = 2 * a**3 / (3 * b**2) - a * t / b - 2 / 3 * x * np.sqrt(x)
    return np.sqrt(2 * np.pi * p0) * t0 / abs(root) * airye(x)[0] * np.exp(exponent)


# ---------------------------------------------------- self-phase modulation alone
def self_phase_modulation(field, gamma, z, alpha=0):
    """[C] 3.52 to 3.54: the power keeps its shape, the phase copies the power."""
    phase = gamma * abs(field) ** 2 * effective_length(alpha, z)
    return field * _m(z).exp(-1j * phase - alpha * z / 2)


def largest_spm_chirp(phi_max, t0):
    return np.sqrt(2 / np.e) * phi_max / t0  # largest value of [C] 3.56: 0.858 phi_max / t0


def rms_spectral_factor_spm(phi_max):
    return np.sqrt(1 + 4 / (3 * np.sqrt(3)) * phi_max**2)  # Gaussian input


def spm_spectrum(w, t0, phi_max, terms=80):
    """Fourier transform of the Gaussian after SPM (unit peak power): [C] fig. 3.5.

    Series of exp(-i phi e^{-t^2/t0^2}); each term is a Gaussian integral.
    """
    total, factor = 0j, 1 + 0j
    for n in range(terms):
        total = total + factor * np.exp(-((w * t0) ** 2) / (2 * (2 * n + 1))) / np.sqrt(2 * n + 1)
        factor = factor * (-1j * phi_max) / (n + 1)
    return np.sqrt(2 * np.pi) * t0 * total


# ------------------------------------------- dispersion and SPM in balance: solitons
def soliton_power(order, beta2, gamma, t0):
    return order**2 * abs(beta2) / (gamma * t0**2)  # [C] 3.58


def soliton(t, t0, beta2, gamma, z, order=1):
    """[C] 3.57 with the phase sign that [C] 3.30 needs; order 2 after Satsuma and Yajima (1974)."""
    m, x, xi = _m(t), t / t0, abs(beta2) * z / t0**2
    unit = m.sqrt(soliton_power(1, beta2, gamma, t0))
    if order == 1:
        return unit / m.cosh(x) * m.exp(-1j * xi / 2)
    top = 4 * (m.cosh(3 * x) + 3 * m.exp(-4j * xi) * m.cosh(x)) * m.exp(-1j * xi / 2)
    return unit * top / (m.cosh(4 * x) + 4 * m.cosh(2 * x) + 3 * m.cos(4 * xi))


# ------------------------------------------------ one strong wave and weak neighbours
def weak_sidebands(offset, z, p0, gamma, beta2, beta3=0, raman=0, carrier=np.inf, pump=0):
    """2 x 2 matrix carrying [a(+W), conj a(-W)] over z beside a constant pump p0.

    Exact while the neighbours stay weak.  It holds cross-phase modulation,
    four-wave mixing and Raman gain together.  ``raman`` is fR (H(W) - 1), with
    H the transform of the delayed response; ``carrier`` = w0 adds self-steepening.
    ``pump`` = fR (H(0) - 1) is zero, unless the response has lost its unit area.
    The pump phase exp(-i gamma p0 (1 + pump) z) is left out.
    """
    up, down = 1 + offset / carrier, 1 - offset / carrier
    beta_up = beta2 * offset**2 / 2 + beta3 * offset**3 / 6
    beta_down = beta2 * offset**2 / 2 - beta3 * offset**3 / 6
    g, r, q = gamma * p0, 1 + raman, 1 + pump
    rates = np.array(
        [
            [-1j * beta_up - 1j * g * (up * (q + r) - q), -1j * g * up * r],
            [1j * g * down * r, 1j * beta_down + 1j * g * (down * (q + r) - q)],
        ]
    )
    return expm(rates * z)


def idler_power(p1, p2, gamma, offset, beta2, z):
    """Degenerate four-wave mixing, no loss, weak signal p2: P3 = P2 (gamma P1/g)^2 sinh^2(g z)."""
    mismatch = beta2 * offset**2 + 2 * gamma * p1
    g = np.sqrt((gamma * p1) ** 2 - (mismatch / 2) ** 2 + 0j)
    return p2 * (gamma * p1 * z) ** 2 * abs(np.sinh(g * z) / (g * z)) ** 2


def idler_power_with_loss(p1, p2, gamma, delta_beta, alpha, z):
    """[C] 3.95 and 3.96, linear phase mismatch only."""
    length = effective_length(alpha, z)
    ripple = 4 * np.exp(-alpha * z) * np.sin(delta_beta * z / 2) ** 2 / (1 - np.exp(-alpha * z)) ** 2
    efficiency = alpha**2 / (alpha**2 + delta_beta**2) * (1 + ripple)
    return efficiency * gamma**2 * p1**2 * p2 * np.exp(-alpha * z) * length**2


def first_idler_null(d, length, wavelength):
    return wavelength / np.sqrt(LIGHT * length * abs(d))  # [C] 3.103, in metres of wavelength


# --------------------------------------------------------------------- Raman alone
def raman_only(field, delayed_power, gamma, z, fraction):
    """Raman and Kerr without dispersion, any pulse: the power is frozen, only the phase moves.

    ``delayed_power`` is the response h convolved with |A|^2.
    """
    return field * np.exp(-1j * gamma * z * ((1 - fraction) * abs(field) ** 2 + fraction * delayed_power))


def raman_response(offset, tau1, tau2):
    """Transform (kernel exp(-i W t)) of the silica response exp(-t/tau2) sin(t/tau1); 1 at W = 0."""
    return (tau1**2 + tau2**2) / (tau2**2 + tau1**2 * (1 + 1j * offset * tau2) ** 2)


def sampled_silica(offset, tau1, tau2, step, count, early=0.0, slow=None, unit_area=False, stretch=1.0):
    """The same transform as a computer sees it: a sum over ``count`` samples instead of an integral.

    ``early``: each sample is read that fraction of a step too late in h, so the response comes early.
    ``slow`` = (weight, tau) adds the slower part.  ``stretch``: distance between samples in h over ``step``.
    """
    rank = np.arange(count)
    t = (rank * stretch + early) * step
    h = (tau1**2 + tau2**2) / (tau1 * tau2**2) * np.exp(-t / tau2) * np.sin(t / tau1)
    if slow:
        h = (1 - slow[0]) * h + slow[0] * (2 * slow[1] - t) / slow[1] ** 2 * np.exp(-t / slow[1])
    h = h / np.sum(h) if unit_area else h * step
    return np.exp(-1j * np.multiply.outer(np.asarray(offset), rank * step)) @ h


def boson_response(offset, tau):
    """Transform of the slower part (2 tau - t)/tau^2 exp(-t/tau) of silica; Lin and Agrawal (2006)."""
    pole = 1 + 1j * offset * tau
    return 2 / pole - 1 / pole**2


def raman_gain(power, gamma, fraction, response):
    """Growth rate (1/m) of the power of a weak wave far from phase matching, ``response`` = H(W)."""
    return 2 * gamma * power * fraction * np.imag(response)


def raman_two_waves(z, pump0, stokes0, gain, ratio, alpha):
    """Pump and Stokes with depletion and equal losses: exact solution of [C] 4.1 and 4.2.

    ``ratio`` = w_pump / w_stokes; gain in 1/(W m) with powers in W.  The photon
    total decays as exp(-alpha z); the Stokes/pump ratio grows exponentially.
    """
    total = (pump0 + ratio * stokes0) * _m(z).exp(-alpha * z)
    grown = ratio * stokes0 / pump0 * _m(z).exp(gain * (pump0 + ratio * stokes0) * effective_length(alpha, z))
    return total / (1 + grown), total / ratio * grown / (1 + grown)


def raman_undepleted(z, pump0, stokes0, gain, alpha):
    """[C] 4.7 and 4.9: valid while the Stokes wave stays small."""
    return pump0 * np.exp(-alpha * z), stokes0 * np.exp(gain * pump0 * effective_length(alpha, z) - alpha * z)


def critical_power(exponent, gain, area, length):
    return exponent * area / (gain * length)  # [C] 4.15 (16, Raman) and 4.19 (21, Brillouin)


# ----------------------------------------------------------------- Brillouin alone
def brillouin_two_waves(z, pump0, reflected0, gain):
    """Pump (+z) and Stokes (-z), no loss, with depletion: exact solution of [C] 4.17 and 4.18.

    ``reflected0`` is the Stokes power leaving at z = 0; pump - Stokes is constant.
    """
    b = reflected0 / pump0
    kept = pump0 * (1 - b)
    decay = b * _m(z).exp(-gain * kept * z)
    return kept / (1 - decay), kept * decay / (1 - decay)


def brillouin_reflected(pump0, seed, gain, length):
    """Stokes power leaving at z = 0 for a seed entering at z = L (one bisection)."""
    low, high = 0.0, pump0
    for _ in range(200):
        middle = (low + high) / 2
        reached = brillouin_two_waves(length, pump0, middle, gain)[1]
        low, high = (middle, high) if reached < seed else (low, middle)
    return (low + high) / 2


def brillouin_undepleted(pump0, seed, gain, alpha, length):
    return seed * np.exp(gain * pump0 * effective_length(alpha, length) - alpha * length)


def brillouin_shift(index, sound_speed, wavelength):
    return 2 * index * sound_speed / wavelength


# ------------------------------------------------------------------ erbium amplifier
def erbium_pump_alone(z, pump0, saturation, absorption):
    """Exact solution of dP/dz = -alpha_p P/(1 + P/Psat), [C] 2.36, by the Lambert function."""
    x0 = pump0 / saturation
    return saturation * lambertw(x0 * np.exp(x0 - absorption * z)).real


def erbium_small_signal_gain(pump0, pump_z, saturation, absorption, gain0):
    """ln(Ps(z)/Ps(0)) where the pump fell from pump0 to pump_z: exact solution of [C] 2.41 and 2.42."""
    x0, x = pump0 / saturation, pump_z / saturation
    return -gain0 / absorption * (x - x0 - np.log(x / x0))
