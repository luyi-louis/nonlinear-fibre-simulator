"""Closed forms and one independent integrator for the solver comparison.

Contract: docs/comparisons/propagation-solvers.md.  Agrawal's convention,
A(t) = sum A(W) exp(-iWt), ps, m, W and rad/ps.  Nothing here imports a port.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as dataclass_field

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import airye

C_NM_PER_PS = 299792.458
BLOW_WOOD = ("blow-wood", 0.18, 12.2e-3, 32e-3)
LIN_AGRAWAL = ("lin-agrawal", 0.245, 12.2e-3, 32e-3)
TAU_B = 96e-3
F_B = 0.21


@dataclass(frozen=True)
class Problem:
    """One physical problem on one grid; the samples are shared by all."""

    name: str
    dt: float
    field: np.ndarray = dataclass_field(repr=False)
    length: float
    beta2: float = 0.0
    beta3: float = 0.0
    gamma: float = 0.0
    shock: bool = False
    raman: tuple | None = None
    wavelength_nm: float = 1550.0
    loss_db_per_m: float = 0.0  # read by the adapters, not by ``reference``

    @property
    def points(self):
        return self.field.size

    @property
    def window(self):
        return self.points * self.dt

    @property
    def omega0(self):
        return 2 * np.pi * C_NM_PER_PS / self.wavelength_nm

    @property
    def omega(self):
        """Relative angular frequency in FFT order, rad/ps."""

        return 2 * np.pi * np.fft.fftfreq(self.points, self.dt)


def time_axis(points, dt):
    return (np.arange(points) - points // 2) * dt


def gaussian(points, dt, width, peak):
    return np.sqrt(peak) * np.exp(
        -time_axis(points, dt) ** 2 / (2 * width**2)
    ).astype(complex)


def sech(points, dt, width, peak):
    return np.sqrt(peak) / np.cosh(time_axis(points, dt) / width) + 0j


# ----------------------------- closed forms -----------------------------
def gaussian_after_beta2(time, width, peak, beta2, z):
    q = width**2 - 1j * beta2 * z
    return np.sqrt(peak) * width / np.sqrt(q) * np.exp(-(time**2) / (2 * q))


def gaussian_after_beta3(time, width, peak, beta2, beta3, z):
    """Gaussian under beta2 and beta3 != 0, as one scaled Airy function."""

    a = (width**2 - 1j * beta2 * z) / 2
    b = beta3 * z / 2
    root = math.copysign(abs(b) ** (1 / 3), b)
    argument = (a**2 / b - time) / root
    scaled = airye(argument)[0]
    exponent = (
        2 * a**3 / (3 * b**2) - a * time / b - 2 / 3 * argument * np.sqrt(argument)
    )
    prefactor = np.sqrt(peak) * width * np.sqrt(2 * np.pi)
    return prefactor * scaled * np.exp(exponent) / abs(root)


def self_phase_modulation(field, gamma, z):
    return field * np.exp(1j * gamma * np.abs(field) ** 2 * z)


def soliton(time, width, peak, beta2, z, order):
    """Fundamental or Satsuma-Yajima N=2 soliton; peak is the input peak."""

    xi = abs(beta2) * z / width**2
    tau = time / width
    if order == 1:
        return np.sqrt(peak) / np.cosh(tau) * np.exp(0.5j * xi)
    top = 4 * (np.cosh(3 * tau) + 3 * np.exp(4j * xi) * np.cosh(tau))
    top = top * np.exp(0.5j * xi)
    bottom = (
        np.cosh(4 * tau) + 4 * np.cosh(2 * tau) + 3 * np.cos(4 * xi)
    )
    return np.sqrt(peak / 4) * top / bottom


def self_steepened_gaussian(time, width, peak, gamma, omega0, z):
    """Dispersionless shocked Gaussian before the shock, by characteristics.

    I is constant along dt/dz = 3*gamma*I/omega0; the phase grows as gamma*I
    along dt/dz = gamma*I/omega0.
    """

    speed = gamma / omega0

    def intensity(at, distance):
        # Newton on I - I0(at - 3 speed I distance), monotone before the shock.
        value = peak * np.exp(-(at**2) / width**2)
        for _ in range(200):
            shifted = at - 3 * speed * value * distance
            launched = peak * np.exp(-(shifted**2) / width**2)
            slope = 1 - launched * 6 * speed * distance * shifted / width**2
            step = (value - launched) / slope
            value = value - step
            if np.max(np.abs(step)) < 1e-14 * peak:
                break
        else:
            raise RuntimeError("characteristics did not converge")
        return value

    final = intensity(time, z)
    # Backwards from (z, time) to z=0 along the phase characteristics.
    samples = time.size

    def rhs(distance, state):
        local = intensity(state[:samples], distance)
        return np.concatenate((speed * local, gamma * local))

    solution = solve_ivp(
        rhs, (z, 0.0), np.concatenate((time, np.zeros(samples))),
        method="DOP853", rtol=1e-12, atol=1e-13,
    )
    phase = -solution.y[samples:, -1]
    return np.sqrt(final) * np.exp(1j * phase)


# ------------------------------- Raman -------------------------------
def raman_time(kind, time, tau1, tau2):
    """Causal response at the given times (zero for t < 0)."""

    shape = (
        (tau1**2 + tau2**2) / (tau1 * tau2**2)
        * np.exp(-np.maximum(time, 0) / tau2)
        * np.sin(np.maximum(time, 0) / tau1)
    )
    if kind == "lin-agrawal":
        boson = (
            (2 * TAU_B - time) / TAU_B**2 * np.exp(-np.maximum(time, 0) / TAU_B)
        )
        shape = (1 - F_B) * shape + F_B * boson
    return np.where(time < 0, 0.0, shape)


def raman_spectrum(kind, omega, tau1, tau2):
    """Analytic integral of h(t) exp(+i omega t) dt; equals 1 at omega = 0."""

    pole = 1 / tau2 - 1j * omega
    value = (
        (tau1**2 + tau2**2) / (tau1 * tau2**2) / tau1 / (pole**2 + 1 / tau1**2)
    )
    if kind == "lin-agrawal":
        slow = 1 / TAU_B - 1j * omega
        boson = 2 / (TAU_B * slow) - 1 / (TAU_B**2 * slow**2)
        value = (1 - F_B) * value + F_B * boson
    return value


def raman_first_moment(kind, tau1, tau2):
    """Integral of t h(t) dt, ps."""

    value = 2 * tau1**2 * tau2 / (tau1**2 + tau2**2)
    if kind == "lin-agrawal":
        # int t (2 tb - t) exp(-t/tb)/tb^2 dt = 2 tb - 2 tb = 0
        value = (1 - F_B) * value
    return value


def initial_raman_rate(problem, width, peak):
    """d<W>/dz at z=0 for a sech input, rad/ps/m, by spectral quadrature."""

    kind, fraction, tau1, tau2 = problem.raman

    def intensity_spectrum(omega):
        x = np.pi * omega * width / 2
        return peak * width * 2 * (x / np.sinh(x) if x else 1.0)

    # int I d/dt(h*I) dt = (1/2pi) int -i W H |I(W)|^2 dW -> W Im(H)
    integral = quad(
        lambda w: w * raman_spectrum(kind, w, tau1, tau2).imag
        * intensity_spectrum(w) ** 2,
        0, 60 / width, limit=400, epsabs=0, epsrel=1e-11,
    )[0] / np.pi
    return -problem.gamma * fraction * integral / (2 * peak * width)


# ----------------------- independent integrator ----------------------
def linear_operator(problem):
    omega = problem.omega
    return 1j * (problem.beta2 * omega**2 / 2 + problem.beta3 * omega**3 / 6)


def shock_factor(problem):
    if not problem.shock:
        return np.ones(problem.points)
    return 1 + problem.omega / problem.omega0


def raman_factor(problem):
    if problem.raman is None:
        return 0.0, np.zeros(problem.points, dtype=complex)
    kind, fraction, tau1, tau2 = problem.raman
    return fraction, raman_spectrum(kind, problem.omega, tau1, tau2)


def reference(problem, steps, *, linear=None, shock=None, raman=None, gamma=None):
    """Constant-step RK4 in the interaction picture; operators may be imposed."""

    linear = linear_operator(problem) if linear is None else linear
    shock = shock_factor(problem) if shock is None else shock
    fraction, response = raman_factor(problem) if raman is None else raman
    gamma = problem.gamma if gamma is None else gamma
    step = problem.length / steps
    half = np.exp(linear * step / 2)
    delayed = fraction != 0

    def slope(spectrum):
        field = np.fft.fft(spectrum)
        power = field.real**2 + field.imag**2
        total = (1 - fraction) * power
        if delayed:
            total = total + fraction * np.fft.fft(np.fft.ifft(power) * response)
        return 1j * gamma * shock * np.fft.ifft(field * total)

    spectrum = np.fft.ifft(problem.field)
    for _ in range(steps):
        moved = half * spectrum
        k1 = half * slope(spectrum)
        k2 = slope(moved + step / 2 * k1)
        k3 = slope(moved + step / 2 * k2)
        k4 = slope(half * (moved + step * k3))
        spectrum = half * (moved + step / 6 * (k1 + 2 * k2 + 2 * k3)) + step / 6 * k4
    return np.fft.fft(spectrum)


# ------------------ operators as written in each source ------------------
def laserfun_linear(problem):
    """get_B removes the discrete slope and value at the central sample."""

    omega = np.fft.fftshift(problem.omega)
    curve = problem.beta2 * omega**2 / 2 + problem.beta3 * omega**3 / 6
    centre = problem.points // 2
    slope = (curve[centre + 1] - curve[centre - 1]) / (
        omega[centre + 1] - omega[centre - 1]
    )
    return 1j * np.fft.ifftshift(curve - slope * omega - curve[centre])


def laserfun_shock(problem):
    """NLSE uses an inclusive frequency grid with only N points."""

    if not problem.shock:
        return np.ones(problem.points)
    grid = 2 * np.pi * np.linspace(
        -0.5 / problem.dt, 0.5 / problem.dt, problem.points
    )
    return 1 + np.fft.ifftshift(grid) / problem.omega0


def sampled_raman(problem, offset=0.0, factor=None):
    """Discrete response: samples at offset + k dt, stored at k dt.

    ``factor`` multiplies the discrete sum; a faithful convolution needs dt.
    """

    if problem.raman is None:
        return 0.0, np.zeros(problem.points, dtype=complex)
    kind, fraction, tau1, tau2 = problem.raman
    factor = problem.dt if factor is None else factor
    time = np.arange(problem.points) * problem.dt + offset
    response = raman_time(kind, time, tau1, tau2)
    return fraction, np.fft.ifft(response) * problem.points * factor


def pylaserpulse_raman(problem, kappa, table_ps, orthogonal=0.0):
    """load_Raman: stretched samples, unit sum, then the factor kappa."""

    if problem.raman is None:
        return 0.0, np.zeros(problem.points, dtype=complex)
    kind, fraction, tau1, tau2 = problem.raman
    count = int(table_ps / problem.dt)
    samples = raman_time(kind, np.linspace(0, table_ps, count), tau1, tau2)
    response = np.zeros(problem.points)
    response[:count] = samples / np.sum(samples)
    return fraction, (
        np.fft.ifft(response) * problem.points * kappa * (1 + orthogonal)
    )


# ----------------------------- observables -----------------------------
def error(field, target):
    return float(np.max(np.abs(field - target)) / np.max(np.abs(target)))


def energy_pj(field, dt):
    return float(np.sum(np.abs(field) ** 2) * dt)


def photon_sum(field, problem):
    spectrum = np.abs(np.fft.ifft(field)) ** 2
    return float(np.sum(spectrum / (problem.omega0 + problem.omega)))


def mean_shift_thz(field, problem):
    spectrum = np.abs(np.fft.ifft(field)) ** 2
    return float(
        np.sum(problem.omega * spectrum) / np.sum(spectrum) / (2 * np.pi)
    )


def compensated(gamma, fraction, kappa):
    """Public (gamma, fR) giving the intended equation despite a factor kappa."""

    scale = 1 - fraction + fraction / kappa
    return gamma * scale, fraction / kappa / scale
