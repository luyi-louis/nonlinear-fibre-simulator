"""Exact solutions where dispersion and the Kerr effect act together.

Same conventions as course_solutions.py: carrier exp(+i w0 t) and
          dA/dz = i (beta2/2) d2A/dt2 - i gamma |A|^2 A.  No simulator is imported.
Sources   [O] C. Peucheret, "All-Optical Signal Processing", ENSSAT
          [C] T. Chartier, 2018
          [D] J. M. Dudley et al., Opt. Express 17, 21497 (2009): modulation instability to full depth
The periodic waves are textbook solutions in Jacobi elliptic functions; no course page is claimed for them.
"""

import mpmath
import numpy as np
from scipy.special import ellipj, ellipk

from tests.theory.course_solutions import _m


# ------------------------------------------------------------ parametric amplifier
def parametric_gain(z, pump, gamma, linear_mismatch):
    """Signal and idler gains beside one constant pump, [O] p. 70: Gi = |r sinh(g z)/g|^2, Gs = 1 + Gi."""
    r, kappa = gamma * pump, linear_mismatch + 2 * gamma * pump
    g = np.sqrt(r**2 - (kappa / 2) ** 2 + 0j)
    idler = abs(r * z * np.sinc(1j * g * z / np.pi)) ** 2
    return 1 + idler, idler


def matched_offset(pump, gamma, beta2):
    """Angular frequency offset of the gain peak, [O] p. 71; also the fastest growing modulation."""
    return np.sqrt(2 * gamma * pump / abs(beta2))


def phase_sensitive_extremes(gain):
    """Signal and idler launched equal: the gain runs between these two as their phase turns, [O] p. 89."""
    return (np.sqrt(gain) + np.sqrt(gain - 1)) ** 2, (np.sqrt(gain) - np.sqrt(gain - 1)) ** 2


# ---------------------------------------------- modulation instability to full depth
def breather(t, z, p0, beta2, gamma, offset):
    """[D] eq. 2: a constant wave p0 modulated at ``offset``; deepest at z = 0, flat far before and after."""
    m, depth = _m(t), 1 - offset**2 * abs(beta2) / (4 * gamma * p0)  # = 2a
    rate, x = 2 * m.sqrt(depth * (1 - depth)), gamma * p0 * z  # = b
    top = (1 - 2 * depth) * m.cosh(rate * x) - 1j * rate * m.sinh(rate * x) + m.sqrt(depth) * m.cos(offset * t)
    return m.sqrt(p0) * top / (m.sqrt(depth) * m.cos(offset * t) - m.cosh(rate * x)) * m.exp(-1j * x)


def breather_peak(p0, beta2, gamma, offset):
    return p0 * (1 + 2 * np.sqrt(1 - offset**2 * abs(beta2) / (4 * gamma * p0))) ** 2


# ------------------------------------------------ periodic waves that never change shape
def _jacobi(name, x, modulus):
    if isinstance(x, mpmath.mpf):
        return mpmath.ellipfun(name, x, m=modulus)
    return dict(zip(("sn", "cn", "dn"), ellipj(x, modulus)))[name]


def standing_wave(name, t, z, scale, beta2, gamma, modulus):
    """"dn" and "cn" live in anomalous dispersion, "sn" in normal dispersion.

    ``scale`` is a duration; modulus -> 1 gives the bright soliton (dn, cn) or the dark one (sn).
    """
    m, phase = _m(t), abs(beta2) * z / (2 * scale**2)
    turns = {"dn": 2 - modulus, "cn": 2 * modulus - 1, "sn": 1 + modulus}[name]
    height = m.sqrt(abs(beta2) / gamma) / scale * (1 if name == "dn" else m.sqrt(modulus))
    return height * _jacobi(name, t / scale, modulus) * m.exp(-1j * turns * phase)


def standing_period(name, scale, modulus):
    return (2 if name == "dn" else 4) * float(ellipk(modulus)) * scale


def moving(field, t, z, offset, beta2):
    """Any solution ``field(t, z)`` moved to a carrier ``offset`` higher: delay beta2 offset z, no other change."""
    m = _m(t)
    return field(t - beta2 * offset * z, z) * m.exp(1j * offset * t - 1j * beta2 * offset**2 * z / 2)


# ------------------------------------------------------------- what any pulse conserves
def invariants(field, dt, beta2, gamma):
    """Energy, momentum and Hamiltonian of a periodic record; the last one ties the signs of beta2 and gamma."""
    w = 2 * np.pi * np.fft.fftfreq(field.size, dt)
    spectrum = abs(np.fft.fft(field)) ** 2 * dt / field.size
    energy = np.sum(spectrum)
    return np.array([energy, np.sum(w * spectrum), beta2 / 2 * np.sum(w**2 * spectrum) + gamma / 2 * np.sum(abs(field) ** 4) * dt])
