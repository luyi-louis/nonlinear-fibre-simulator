"""Exact solutions for guided modes, Gaussian beams, rods, lenses and speckle, as in the lecture courses.

No simulator is imported.  Every function is a formula, or one root or integral of a formula.

Sources   [G] T. Chartier, "Propagation guidée", ENSSAT 2018 (printed page numbers; PDF page = printed + 6)
          [P] C. Peucheret, "Linear Propagation in Optical Fibres", ENSSAT (slide numbers)
          [S] C. Peucheret, "Space multiplexing", ENSSAT (slide numbers)
          [B] F. Bretenaker, "Laser Physics", 2015 (printed page numbers; PDF page = printed + 22)
          [T] textbook result, no page in the courses at hand; the name is given
Radii     w is the 1/e radius of the field, 1/e^2 of the intensity, as in [G] 6.77 and [B] 11.39.
Units     any consistent set of lengths.
"""

import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.special import eval_genlaguerre, eval_hermite, gammaln, j1, jn_zeros, jv, kv

LIGHT = 299792458.0  # m/s


# ------------------------------------------------------------------ step-index fibre
def normalised_frequency(radius, wavelength, n1, n2):
    return 2 * np.pi * radius / wavelength * np.sqrt(n1**2 - n2**2)  # [G] 6.40


def cut_offs(l, count):
    """V where LP_l1, LP_l2... appear: zeros of J_{l-1}, and 0 for LP01.  [G] p. 69: 2.405."""
    return np.r_[0.0, jn_zeros(1, count - 1)] if l == 0 else jn_zeros(l - 1, count)


def characteristic(l, u, v):
    """[G] 6.46 and [P] slide 23 without their denominators: zero for a guided mode, u^2 + v^2 = V^2."""
    return u * jv(l - 1, u) * kv(l, v) + v * kv(l - 1, v) * jv(l, u)


def lp_modes(big_v):
    """All guided LP_lm as (l, m, u, v).  The root of LP_lm lies between its cut-off and the m-th zero of J_l.

    Solved for ln v: just above its cut-off an LP_0m mode has v = exp(-1/small), b = 1e-29 at V = 3.84.
    """
    found, l = [], 0
    while True:
        starts = cut_offs(l, int(big_v / np.pi) + 3)
        starts = starts[starts < big_v]
        if len(starts) == 0:
            return found
        for m, (low, high) in enumerate(zip(starts, jn_zeros(l, len(starts))), 1):
            u_of = lambda t: math.sqrt(big_v**2 - math.exp(2 * t))
            least = math.sqrt(big_v**2 - high**2) if high < big_v else (1e-300 if l == 0 else 1e-6)
            most = math.sqrt(big_v**2 - low**2) * (1 - 1e-13)
            t = brentq(lambda t: characteristic(l, u_of(t), math.exp(t)), math.log(least), math.log(most), xtol=1e-15, rtol=1e-14)
            found.append((l, m, u_of(t), math.exp(t)))
        l += 1


def number_of_modes(big_v):
    """Even and odd counted, polarisation not: [P] slide 26, blue curve."""
    return sum(1 if l == 0 else 2 for l, _, _, _ in lp_modes(big_v))


def normalised_constant(u, v):
    return v**2 / (u**2 + v**2)  # b, [G] 6.47


def effective_index(u, v, n1, n2):
    return np.sqrt(n2**2 + normalised_constant(u, v) * (n1**2 - n2**2))  # [G] 6.47


def lp_profile(rho, l, u, v):
    """[G] 6.49 without its angular factor, rho = r/a."""
    rho = np.asarray(rho, dtype=float)
    outside = np.maximum(rho, 1)
    return np.where(rho <= 1, jv(l, u * rho), jv(l, u) / kv(l, v) * kv(l, v * outside))


def lp_norm(l, u, v):
    """Integral of R^2 rho d(rho), in closed form (Lommel integrals)."""
    core = (jv(l, u) ** 2 - jv(l - 1, u) * jv(l + 1, u)) / 2
    cladding = (kv(l - 1, v) * kv(l + 1, v) / kv(l, v) ** 2 - 1) * jv(l, u) ** 2 / 2
    return core + cladding


def _radial(function, v):
    return quad(function, 0, 1, epsabs=1e-13, epsrel=1e-12)[0] + quad(function, 1, 1 + 45 / v, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def effective_area(l, u, v):
    """(integral of I)^2 / integral of I^2, in units of a^2.  The angular factor cos^2 gives 4/3 when l > 0."""
    fourth = _radial(lambda x: lp_profile(x, l, u, v) ** 4 * x, v)
    return 2 * np.pi * lp_norm(l, u, v) ** 2 / fourth * (1 if l == 0 else 2 / 3)


def gaussian_overlap(width, u, v):
    """[G] 6.78 for LP01, width = w/a."""
    product = _radial(lambda x: lp_profile(x, 0, u, v) * np.exp(-((x / width) ** 2)) * x, v)
    return product / math.sqrt(lp_norm(0, u, v) * width**2 / 4)


def best_gaussian(big_v):
    """w/a that maximises [G] 6.78, and the maximum."""
    _, _, u, v = lp_modes(big_v)[0]
    best = minimize_scalar(lambda width: -gaussian_overlap(width, u, v), bounds=(0.5, 12), method="bounded", options={"xatol": 1e-9})
    return best.x, -best.fun


def marcuse(big_v, middle=1.619):
    """Empirical fit of the previous function, Marcuse (1977).  [G] 6.79 prints 1.65 for 1.619."""
    return 0.65 + middle * big_v**-1.5 + 2.879 * big_v**-6.0


def petermann(u, v):
    """Exact Petermann II radius w/a of LP01: sqrt(2 int R^2 / int R'^2) = sqrt2 J1(u) / (v J0(u)) [T, Hussey and Martinez 1985]."""
    return math.sqrt(2) * jv(1, u) / (v * jv(0, u))


def second_moment_radius(u, v):
    """Half the D4-sigma width of LP01, in units of a."""
    return math.sqrt(2 * _radial(lambda x: lp_profile(x, 0, u, v) ** 2 * x**3, v) / lp_norm(0, u, v))


def waveguide_dispersion(radius, wavelength, n1, delta):
    """[G] TD 6, eq. 1 and 2, with the exact b(V) and constant indices, in s/m^2 (1e-6 s/m^2 = 1 ps/nm/km)."""
    n2 = n1 * math.sqrt(1 - 2 * delta)

    def beta(x):
        u, v = lp_modes(2 * np.pi * radius * n1 * math.sqrt(2 * delta) / x)[0][2:]
        return 2 * np.pi * n2 / x * (1 + normalised_constant(u, v) * delta)

    step = 0.02 * wavelength
    near = np.array([beta(wavelength + k * step) for k in range(-3, 4)])
    first = near @ [-1, 9, -45, 0, 45, -9, 1] / 60 / step
    second = near @ [2, -27, 270, -490, 270, -27, 2] / 180 / step**2
    return -(2 * wavelength * first + wavelength**2 * second) / (2 * np.pi * LIGHT)


def rudolph_neumann(big_v, slope=0.996):
    """Empirical b(V) of LP01, Rudolph and Neumann (1976).  [G] p. 158 prints 1 for 0.996."""
    return (1.1428 - slope / big_v) ** 2


# --------------------------------------------------------------- parabolic-index fibre
def parabolic_beta(order, k0, n1, radius, delta):
    """[G] TD 7, eq. 17; order = m + n."""
    return k0 * n1 * np.sqrt(1 - 2 * (order + 1) * np.sqrt(2 * delta) / (k0 * n1 * radius))


def parabolic_width(radius, big_v):
    """w of the fundamental mode, from xi = sqrt(V) x / a and exp(-xi^2/2): [G] TD 7, eq. 10 and 15."""
    return radius * np.sqrt(2 / big_v)


def parabolic_group_delay(order, k0, n1, radius, delta):
    """c d(beta)/d(omega) with constant indices: exact derivative of eq. 17 ([G] TD 7, question 10)."""
    s = (order + 1) * np.sqrt(2 * delta) / radius
    return n1 * (k0 * n1 - s) / np.sqrt((k0 * n1) ** 2 - 2 * k0 * n1 * s)


def lattice_shift(m, n, spacing, width):
    """Rise of beta^2 when second derivatives become three-point differences, to order spacing^2.

    First-order perturbation: (h^2/12) <d^4/dx^4 + d^4/dy^4> on a Hermite-Gauss mode.
    """
    moment = lambda q: 3 * (2 * q * q + 2 * q + 1)
    return spacing**2 / 12 * (moment(m) + moment(n)) / width**4


def hermite_gauss(x, n, width):
    """Unit-power mode of one transverse dimension: [B] 11.37 in the waist, [G] TD 7 eq. 15."""
    x = np.asarray(x, dtype=float)
    scale = math.sqrt(math.sqrt(2 / np.pi) / (2.0**n * math.factorial(n) * width))
    return scale * eval_hermite(n, math.sqrt(2) * x / width) * np.exp(-((x / width) ** 2))


def laguerre_gauss(r, p, l, width):
    """Radial part, unit power once multiplied by exp(i l theta): [B] 11.38 without its (1 + delta_0m)."""
    t = 2 * np.asarray(r, dtype=float) ** 2 / width**2
    scale = math.sqrt(2 * math.factorial(p) / (np.pi * math.factorial(p + abs(l)))) / width
    return scale * t ** (abs(l) / 2) * eval_genlaguerre(p, abs(l), t) * np.exp(-t / 2)


def four_mode_overlap(orders, width):
    """Integral of four 1-D Hermite-Gauss modes.  Gauss-Hermite quadrature is exact for these polynomials."""
    nodes, weights = np.polynomial.hermite.hermgauss(sum(orders) // 2 + 2)
    x = nodes * width / 2  # the four envelopes give exp(-4 x^2/w^2)
    bare = [hermite_gauss(x, n, width) * np.exp((x / width) ** 2) for n in orders]
    return width / 2 * float(np.sum(weights * np.prod(bare, axis=0)))


def offset_launch(group, offset, width):
    """Share of a Gaussian beam of the mode's own width, launched off axis, found in the modes m + n = group.

    Poisson law of mean (offset/width)^2 [T, coherent states]; group 0 is [G] 6.81.
    """
    mean = (offset / width) ** 2
    return float(np.exp(-mean + group * np.log(mean) - gammaln(group + 1)))


# --------------------------------------------------------------------------- splices
def splice(w1, w2, offset=0.0, tilt=0.0, gap=0.0, wavenumber=1.0):
    """Power passed between two Gaussian modes, any mixture of misfits, from complex beam parameters.

    [G] 6.80 to 6.82 are its special cases with w1 = w2.  ``wavenumber`` = k0 n.
    """
    a = wavenumber / 2 / (wavenumber * w1**2 / 2 + 1j * gap)  # field 1 is exp(-a r^2) after the gap
    b = 1 / w2**2
    peak = 2 * a.real / np.pi * 2 * b / np.pi  # both of unit power
    linear = 2 * b * offset + 1j * wavenumber * tilt
    overlap = np.pi / (a + b) * np.exp(linear**2 / (4 * (a + b)) - b * offset**2)
    return float(peak * abs(overlap) ** 2)


# -------------------------------------------------------------------- Gaussian beams
def rayleigh(waist, wavelength, quality=1.0):
    return np.pi * waist**2 / (quality * wavelength)  # [B] 11.42; quality = M^2


def q_in(waist, wavelength, z, quality=1.0):
    return z - 1j * rayleigh(waist, wavelength, quality)  # [B] 11.41


def through(matrix, q):
    (a, b), (c, d) = matrix
    return (a * q + b) / (c * q + d)  # [B] 12.38


def width_of(q, wavelength, quality=1.0):
    return np.sqrt(quality * wavelength / (np.pi * np.imag(1 / q)))  # [B] 11.40


def curvature_of(q):
    return 1 / np.real(1 / q)  # [B] 11.40


def thin_lens(focal):
    return np.array([[1.0, 0.0], [-1 / focal, 1.0]])  # [B] 10.14


def gap(length, index=1.0):
    return np.array([[1.0, length / index], [0.0, 1.0]])  # [B] 10.13


def quality_factor(order):
    """M^2 of a Hermite-Gauss mode along one axis: 2 n + 1; of a Laguerre-Gauss mode: 2 p + |l| + 1 [T, Siegman]."""
    return 2 * order + 1


def truncated_width(level):
    """D4-sigma over 2 w for a Gaussian image cut to zero below ``level`` times its peak."""
    depth = -np.log(level)
    return np.sqrt((1 - (1 + depth) * level) / (1 - level))


# ------------------------------------------------------------------- gradient-index rod
def rod(n0, gradient, length):
    """[r, n dr/dz] through n = n0 (1 - g^2 r^2/2): exponential of dr/dz = p/n0, dp/dz = -n0 g^2 r."""
    return expm(np.array([[0.0, 1 / n0], [-n0 * gradient**2, 0.0]]) * length)


def image_through(matrix, distance):
    """Object ``distance`` before the element: (distance of the image behind it, magnification)."""
    (a, b), (c, d) = matrix @ gap(distance)
    behind = -b / d
    return behind, a + behind * c


def rod_aperture(n0, edge_index):
    return np.sqrt(n0**2 - edge_index**2)  # [G] 6.6, with the index at the edge


# --------------------------------------------------------------- lenses, prism, Snell
def refraction_angle(angle, before, after):
    return np.arcsin(before * np.sin(angle) / after)  # [T, Snell]; [G] 6.5 at a fibre face


def thick_lens(index, r1, r2, thickness):
    """Radii positive when the centre lies behind the surface; returns the matrix and 1/f of the lensmaker."""
    surface = lambda before, after, radius: np.array([[1.0, 0.0], [-(after - before) / radius, 1.0]])
    matrix = surface(index, 1.0, r2) @ gap(thickness, index) @ surface(1.0, index, r1)
    power = (index - 1) * (1 / r1 - 1 / r2 + (index - 1) * thickness / (index * r1 * r2))
    return matrix, power


def sphere_crossing(height, index, radius):
    """Exact place where a ray parallel to the axis crosses it after one spherical surface, from the vertex."""
    i = np.arcsin(height / radius)
    t = refraction_angle(i, 1.0, index)
    return radius * (1 - np.cos(i)) + height / np.tan(i - t)


def minimum_deviation(apex, index):
    return 2 * np.arcsin(index * np.sin(apex / 2)) - apex  # [T, Fraunhofer]


def prism_deviation(incidence, apex, index):
    inside = refraction_angle(incidence, 1.0, index)
    return incidence + refraction_angle(apex - inside, index, 1.0) - apex


# ----------------------------------------------------------------------------- speckle
def speckle_contrast(polarisation, phasors=np.inf):
    """sqrt((1 + P^2)/2) [T, Goodman]; a sum of N phasors of equal size lowers its square by 1/N."""
    return np.sqrt((1 + polarisation**2) / 2 * (1 - 1 / phasors))


def intensity_law(level, polarisation=1.0):
    """Probability that I exceeds level times its mean [T, Goodman]."""
    if polarisation == 1:
        return np.exp(-level)
    if polarisation == 0:
        return (1 + 2 * level) * np.exp(-2 * level)
    strong, weak = (1 + polarisation) / 2, (1 - polarisation) / 2
    return (strong * np.exp(-level / strong) - weak * np.exp(-level / weak)) / (strong - weak)


def disc_correlation(lag, diameter, period):
    """Normalised intensity correlation behind a disc: (2 J1(x)/x)^2, x = pi D lag/period; first zero at 1.22 period/D."""
    x = np.pi * diameter * np.asarray(lag, dtype=float) / period
    safe = np.where(x == 0, 1, x)
    return np.where(x == 0, 1.0, (2 * j1(safe) / safe) ** 2)


def slit_correlation(lag, width, period):
    """Same behind a slit of ``width`` samples: ratio of sines, first zero exactly at period/width."""
    lag = np.asarray(lag, dtype=float)
    below = width * np.sin(np.pi * lag / period)
    safe = np.where(below == 0, 1, below)
    return np.where(below == 0, 1.0, (np.sin(np.pi * width * lag / period) / safe) ** 2)


def shifted_disc_correlation(shift):
    """Intensity correlation after a disc moved by ``shift`` diameters: overlap area, squared."""
    return (2 / np.pi * (np.arccos(shift) - shift * np.sqrt(1 - shift**2))) ** 2


# ------------------------------------------------ what a finite grid must do to the modes
def averaged_step_shift(u, v):
    """Error in b of LP01, over (h/a)^2, on a square grid whose step is averaged over each pixel.

    First-order perturbation.  Averaging adds (h^2/24) of the Laplacian of the index; three-point
    differences add (h^2/12) (psi_xx^2 + psi_yy^2), that is 3/4 of (h^2/12) (Laplacian psi)^2.
    """
    norm = lp_norm(0, u, v)
    smear = 2 * jv(0, u) * (-u * jv(1, u)) / (24 * norm)
    core = (jv(0, u) ** 2 + jv(1, u) ** 2) / 2 / norm
    return smear + (u**4 * core + v**4 * (1 - core)) / (16 * (u**2 + v**2))


def misfit_area_shift(excess, u, v):
    """Error in b of LP01 when the lit pixels cover ``excess`` a^2 more than the disc."""
    return excess * jv(0, u) ** 2 / (2 * np.pi * lp_norm(0, u, v))
