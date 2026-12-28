"""Exact formulas of dispersive elements, pulse limits and optical filters.

No simulator is imported here.  The gratings and prisms are not worked out in
the courses, which only name them ([J] p. 77, [W] p. 45): the exact phase is
derived here in one line and the textbook formulas are checked against it.

Sources   [P] C. Peucheret, "Linear Propagation in Optical Fibres", ENSSAT
          [W] C. Peucheret, "Wavelength Division Multiplexing Systems", ENSSAT
          [J] M. Joffre, "Optique non linéaire en régimes continu et femtoseconde", 2014
          [T] E. B. Treacy, IEEE J. Quantum Electron. 5, 454 (1969)
          [F] R. L. Fork, O. E. Martinez, J. P. Gordon, Opt. Lett. 9, 150 (1984)
Phase     phi(w) is the phase gained by the wave w: the group delay is d(phi)/dw ([J] 1.41),
          the group-delay dispersion (GDD) its second derivative, the third order (TOD) its third.
Units     SI, except Sellmeier coefficients, in micrometres as everywhere.
Numbers   floats, arrays, or mpmath numbers (for derivatives to 30 digits).
"""

import math

import mpmath
import numpy as np
from scipy.special import gamma as gamma_function
from scipy.special import kve

LIGHT = 299792458.0  # m/s
ROOT_LN2 = math.sqrt(math.log(2))
FWHM_GAUSSIAN = 2 * ROOT_LN2  # 1.665 T0, [P] p. 67
FWHM_SECH = 2 * math.acosh(math.sqrt(2))  # 1.763 T0


def _m(x):
    return mpmath if isinstance(x, (mpmath.mpf, mpmath.mpc)) else np


# ------------------------------------------------- pulses: widths, energies, spectra
GAUSSIAN_PRODUCT = 2 * math.log(2) / math.pi  # 0.441, [P] p. 68
SECH_PRODUCT = (FWHM_SECH / math.pi) ** 2  # 0.315
LORENTZIAN_PRODUCT = math.sqrt(math.sqrt(2) - 1) * math.log(2) / math.pi  # 0.142, field 1/(1 + t^2)


def gaussian_peak_power(energy, fwhm):
    return energy / fwhm * FWHM_GAUSSIAN / math.sqrt(math.pi)  # 0.939 E/T


def sech_peak_power(energy, fwhm):
    return energy / fwhm * FWHM_SECH / 2  # 0.881 E/T


def lorentzian_peak_power(energy, fwhm):
    return energy / fwhm * 4 * math.sqrt(math.sqrt(2) - 1) / math.pi  # field sqrt(P)/(1 + (t/tau)^2)


def supergaussian_fwhm(t0, m):
    return 2 * math.log(2) ** (1 / (2 * m)) * t0  # [P] p. 70


def supergaussian_energy(p0, t0, m):
    return 2 * p0 * t0 * gamma_function(1 + 1 / (2 * m))


def supergaussian_rms(t0, m):
    return t0 * math.sqrt(gamma_function(3 / (2 * m)) / gamma_function(1 / (2 * m)))


def gaussian_spectrum(w, t0, p0):
    return np.sqrt(2 * np.pi * p0) * t0 * np.exp(-((w * t0) ** 2) / 2)  # [P] p. 68, [J] A.19


def sech_spectrum(w, t0, p0):
    return np.pi * t0 * np.sqrt(p0) / np.cosh(np.pi * w * t0 / 2)


def lorentzian_spectrum(w, tau, p0):
    return np.pi * tau * np.sqrt(p0) * np.exp(-abs(w) * tau)


def supergaussian_spectrum(w, t0, m, p0=1.0):
    """Transform of sqrt(P0) exp(-(t/T0)^2m / 2), the lower figures of [P] p. 70: cosine series, Gamma function."""
    with mpmath.workdps(60 + int((w * t0) ** 2)):
        x, order = mpmath.mpf(float(w)) * t0, mpmath.mpf(1) / (2 * m)
        term = lambda k: (-1) ** int(k) * x ** (2 * k) / mpmath.factorial(2 * k) * mpmath.mpf(2) ** ((2 * k + 1) * order) * mpmath.gamma((2 * k + 1) * order) / m
        total, k = mpmath.mpf(0), 0
        while True:
            piece = term(k)
            total += piece
            k += 1
            if k > abs(x) and abs(piece) < mpmath.mpf(10) ** -30:
                break
        return float(total) * t0 * math.sqrt(p0)


def sech_autocorrelation(x):
    """Autocorrelation of sech^2(t/T0) at delay x T0, 1 at zero; half at 1.543 times the pulse width, [J] p. 103."""
    return 3 * (x / np.tanh(x) - 1) / np.sinh(x) ** 2


# --------------------------------------------------- quadratic phase on a chirped Gaussian
def chirped_product(chirp):
    return GAUSSIAN_PRODUCT * math.sqrt(1 + chirp**2)  # [P] p. 86


def best_gdd(t0, chirp):
    """GDD that gives the shortest pulse, for exp(-(1 - iC) t^2/(2 T0^2)): z_m of [P] p. 86 times beta2."""
    return -chirp * t0**2 / (1 + chirp**2)


def shortest(t0, chirp):
    return t0 / math.sqrt(1 + chirp**2)  # reached at best_gdd; the peak power is sqrt(1 + C^2) times higher


def stretching_gdd(t0, t1):
    return t0 * math.sqrt(t1**2 - t0**2)  # takes an unchirped T0 to T1: [P] p. 72 solved for beta2 z


# --------------------------------------------------------------- pair of parallel gratings
def diffraction_angle(wavelength, period, incidence):
    return _m(wavelength).asin(wavelength / period - _m(wavelength).sin(incidence)) if _m(wavelength) is mpmath else np.arcsin(wavelength / period - np.sin(incidence))


def angular_dispersion(wavelength, period, incidence):
    return 1 / (period * np.cos(diffraction_angle(wavelength, period, incidence)))  # [W] p. 45, order 1


def grating_phase(w, gap, period, incidence):
    """One pass, ``gap`` measured perpendicular to the gratings; a term linear in w (a pure delay) is left out.

    Between two gratings the wave keeps kx = 2 pi/d - k sin(incidence): it gains
    L kz with kz = sqrt(k^2 - kx^2).  Everything else in the path is linear in w.
    """
    m = _m(w)
    k = w / LIGHT
    return gap * m.sqrt(k**2 - (2 * m.pi / period - k * m.sin(incidence)) ** 2)


def grating_group_delay(w, gap, period, incidence):
    """[T]: the group delay is the length of the ray over c, L (1 + cos(theta)) / (c cos(alpha))."""
    m = _m(w)
    angle = diffraction_angle(2 * m.pi * LIGHT / w, period, incidence)
    return gap * (1 + m.cos(incidence - angle)) / (LIGHT * m.cos(angle))


def grating_gdd(wavelength, gap, period, incidence):
    """One pass, [T] eq. 5b: always negative.  Two passes: twice as much."""
    angle = diffraction_angle(wavelength, period, incidence)
    return -(wavelength**3) * gap / (2 * np.pi * LIGHT**2 * period**2 * np.cos(angle) ** 3)


def grating_tod(wavelength, gap, period, incidence):
    """One pass: always of the sign opposite to the GDD."""
    angle = diffraction_angle(wavelength, period, incidence)
    ratio = 1 + wavelength / period * np.sin(angle) / np.cos(angle) ** 2
    return -3 * wavelength / (2 * np.pi * LIGHT) * ratio * grating_gdd(wavelength, gap, period, incidence)


# -------------------------------------------------------------------------- bulk glass
SILICA = ((0.6961663, 0.4079426, 0.8974794), (0.0684043**2, 0.1162414**2, 9.896161**2))  # Malitson 1965
BK7 = ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653))  # Schott
SF10 = ((1.62153902, 0.256287842, 1.64447552), (0.0122241457, 0.0595736775, 147.468793))  # Schott N-SF10
SAPPHIRE = ((1.4313493, 0.65054713, 5.3414021), (0.0726631**2, 0.1193242**2, 18.028251**2))  # Malitson 1972, ordinary


def refractive_index(wavelength, glass):
    """Sellmeier equation, [P] p. 92; C in um^2."""
    u = (wavelength * 1e6) ** 2
    return _m(wavelength).sqrt(1 + sum(b * u / (u - c) for b, c in zip(*glass)))


def index_derivatives(wavelength, glass):
    """n, n', n'' and n''' with respect to the wavelength (1/m, 1/m^2, 1/m^3), by hand from the Sellmeier equation."""
    x = np.asarray(wavelength, dtype=float) * 1e6
    u = x**2
    g1 = -sum(b * c / (u - c) ** 2 for b, c in zip(*glass))
    g2 = 2 * sum(b * c / (u - c) ** 3 for b, c in zip(*glass))
    g3 = -6 * sum(b * c / (u - c) ** 4 for b, c in zip(*glass))
    n = refractive_index(x * 1e-6, glass)
    n1 = x * g1 / n
    n2 = (g1 + 2 * u * g2 - n1**2) / n
    n3 = (6 * x * g2 + 4 * x**3 * g3 - 3 * n1 * n2) / n
    return n, n1 * 1e6, n2 * 1e12, n3 * 1e18


def group_index(wavelength, glass):
    n, n1, _, _ = index_derivatives(wavelength, glass)
    return n - wavelength * n1  # [P] p. 92


def glass_beta2(wavelength, glass):
    return wavelength**3 / (2 * np.pi * LIGHT**2) * index_derivatives(wavelength, glass)[2]


def glass_beta3(wavelength, glass):
    _, _, n2, n3 = index_derivatives(wavelength, glass)
    return -(wavelength**4) / (4 * np.pi**2 * LIGHT**3) * (3 * n2 + wavelength * n3)


def material_dispersion(wavelength, glass):
    """D in s/m^2: -(wavelength/c) n''; [P] p. 92 prints it without the wavelength."""
    return -wavelength / LIGHT * index_derivatives(wavelength, glass)[2]


def dispersion_slope(wavelength, glass):
    _, _, n2, n3 = index_derivatives(wavelength, glass)
    return -(n2 + wavelength * n3) / LIGHT


# ------------------------------------------------------------------- D, slope, beta2, beta3
def d_from_beta2(beta2, wavelength):
    return -2 * np.pi * LIGHT / wavelength**2 * beta2  # [P] p. 88


def slope_from_betas(beta2, beta3, wavelength):
    return 4 * np.pi * LIGHT / wavelength**3 * (beta2 + np.pi * LIGHT / wavelength * beta3)  # [P] p. 88


def beta2_from_d(d, wavelength):
    return -(wavelength**2) / (2 * np.pi * LIGHT) * d


def beta3_from_d(d, slope, wavelength):
    return (wavelength**2 / (2 * np.pi * LIGHT)) ** 2 * (2 * d / wavelength + slope)  # [P] p. 88


# --------------------------------------------------------------------------- pair of prisms
def prism_exit_angle(index, apex, index_centre):
    """Exit angle, for the incidence of minimum deviation at the centre of the spectrum."""
    m = _m(index)
    asin = m.asin if m is mpmath else np.arcsin
    incidence = asin(index_centre * m.sin(apex / 2))
    return asin(index * m.sin(apex - asin(m.sin(incidence) / index)))


def prism_phase(w, apexes, glass, apex, wavelength_centre, line_angle):
    """One pass from the tip of the first prism to the tip of the second, [F]: (w/c) l cos(beta).

    ``apexes`` is the distance l between the tips, beta the angle between the ray
    and the line of the tips, whose direction is ``line_angle``.  Glass crossed
    away from the tips only adds bulk glass.
    """
    m = _m(w)
    index = refractive_index(2 * m.pi * LIGHT / w, glass)
    centre = refractive_index(m.mpf(wavelength_centre) if m is mpmath else wavelength_centre, glass)
    return w / LIGHT * apexes * m.cos(prism_exit_angle(index, apex, centre) - line_angle)


def prism_gdd_brewster(wavelength, apexes, glass, beta):
    """[F], one pass through one pair at the tips, for prisms cut at Brewster's angle (tan(apex/2) = 1/n)."""
    n, n1, n2, _ = index_derivatives(wavelength, glass)
    curvature = 2 * apexes * ((n2 + (2 * n - 1 / n**3) * n1**2) * np.sin(beta) - 2 * n1**2 * np.cos(beta))
    return wavelength**3 / (2 * np.pi * LIGHT**2) * curvature


def grism_phase(w, separation, incidence, period, apex, glass, wavelength_centre, wavelengths, detached=False):
    """One pass through a pair of grisms, order -1, mpmath only.  Two plane-wave paths between fixed points: k.r.

    From tip to tip: (w/c) l cos(exit angle - line), l = separation / cos(line), the line
    of the tips lying along the most deviated of ``wavelengths``.  Grating ruled on the
    prism: nothing more.  Grating detached from it: the second grating touches its prism at
    the farthest ray, ``reach`` from the tip, which adds (w/c) reach sin(angle on that face).
    The gratings themselves give a constant phase at a fixed groove.
    """
    m, half = mpmath, mpmath.mpf(apex) / 2
    wavelength = lambda x: 2 * m.pi * LIGHT / x
    order = lambda x: m.sin(incidence) - wavelength(x) / period
    index = lambda x: refractive_index(wavelength(x), glass)
    colours = [2 * m.pi * LIGHT / m.mpf(float(v)) for v in wavelengths]
    if not detached:
        leave = lambda x: m.asin(index(x) * m.sin(2 * half + m.asin(order(x) / index(x))))
        line = max(leave(x) for x in colours)
        return w / LIGHT * separation / m.cos(line) * m.cos(leave(w) - line)
    centre = 2 * m.pi * LIGHT / m.mpf(wavelength_centre)
    tilt = m.asin(order(centre)) + m.asin(index(centre) * m.sin(half)) - half  # least deviation at the centre
    outer = lambda x: half + tilt - m.asin(order(x))
    inner = lambda x: m.asin(m.sin(outer(x)) / index(x))
    leave = lambda x: m.asin(index(x) * m.sin(2 * half - inner(x)))
    line = max(leave(x) for x in colours)
    reach = max(separation * (m.tan(line) - m.tan(leave(x))) * m.cos(2 * half - inner(x)) / m.cos(inner(x)) for x in colours)
    return w / LIGHT * (separation / m.cos(line) * m.cos(leave(w) - line) + reach * m.sin(outer(w)))


# ------------------------------------------------------------------------------- filters
def filter_time(bandwidth):
    """Time constant tau of the field filter exp(-w^2 tau^2/2) whose power width at half maximum is ``bandwidth`` (Hz)."""
    return ROOT_LN2 / (np.pi * bandwidth)


def gaussian_filtered(t, t0, p0, tau, chirp=0):
    """Gaussian pulse after a Gaussian filter: tau^2 adds to T0^2, as i beta2 z does in [P] p. 71."""
    q = t0**2 / (1 - 1j * chirp)
    return np.sqrt(p0 * q / (q + tau**2) + 0j) * np.exp(-(t**2) / (2 * (q + tau**2)))


def filtered_energy_fraction(t0, tau, chirp=0, offset=0):
    """Energy kept when the pulse sits ``offset`` (rad/s) away from the filter."""
    a, b = t0**2 / (1 + chirp**2), tau**2
    return math.sqrt(a / (a + b)) * math.exp(-(offset**2) * a * b / (a + b))


def second_order_filter_energy(t0, corner):
    """Energy kept by the field filter exp(-(w/corner)^4/2): a Bessel function K of order 1/4."""
    s = (t0 * corner) ** 2
    return s / (2 * math.sqrt(math.pi)) * kve(0.25, s**2 / 8)


def cascade_narrowing(number, m):
    return number ** (-1 / (2 * m))  # half-power width of N identical filters over that of one, [W] p. 65


def lyot_transmission(frequency, birefringence, thickness, wavelength):
    """Power through a birefringent plate between polarisers tuned to ``wavelength``: a squared cosine."""
    return np.cos(np.pi * birefringence * thickness * (frequency / LIGHT - 1 / wavelength)) ** 2
