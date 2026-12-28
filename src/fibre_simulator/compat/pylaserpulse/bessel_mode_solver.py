"""Faithful GPL-3.0-or-later port of pyLaserPulse's Bessel mode solver."""

import numbers

import numpy as np
from scipy.optimize import root
from scipy.special import jv, kn


__all__ = ("bessel_mode_solver",)


class bessel_mode_solver:
    """Find modes supported by an ideal step-index fibre."""

    def __init__(self, core_rad, clad_rad, n_co, n_cl, wl, tol=1e-9):
        self.k = 2 * np.pi / wl
        self.core_rad = core_rad
        self.clad_rad = clad_rad
        self.n_co = n_co
        self.n_cl = n_cl
        self.V = self.k * self.core_rad * np.sqrt(
            self.n_co**2 - self.n_cl**2
        )
        self.m = 0
        self.number = 0
        self.tol = tol

    def LP_eigenvalue_equation(self, u):
        """Evaluate the native LP eigenvalue equation at ``u``."""
        w = np.sqrt(self.V**2 - u**2)
        term_1 = jv(self.m, u) / (u * jv(self.m - 1, u))
        term_2 = kn(self.m, w) / (w * kn(self.m - 1, w))
        return term_1 + term_2

    def root_func(self, u):
        """Delegate one eigenvalue solve to SciPy's ``root``."""
        return root(self.LP_eigenvalue_equation, u, tol=self.tol)

    def solve(self, max_modes=500):
        """Find the LP modes using the source's fixed scan and root filter."""
        beta_list = []
        u_list = []
        w_list = []
        m_list = []
        l_list = []
        self.num_modes = 0
        roots = [0]
        interval = np.arange(0, self.V, self.V * 1e-4)

        with np.errstate(all="ignore"):
            while len(roots) and self.num_modes < max_modes:
                guesses = np.argwhere(
                    np.abs(
                        np.diff(
                            np.sign(
                                self.LP_eigenvalue_equation(interval)
                            )
                        )
                    )
                )
                sols = map(self.root_func, interval[guesses])
                roots = [s.x for s in sols if s.success]
                roots = np.unique(
                    [
                        np.round(r / self.tol) * self.tol
                        for r in roots
                        if (r > 0 and r < self.V)
                    ]
                ).tolist()
                roots_num = len(roots)

                if roots_num:
                    degeneracy = 1 if self.m == 0 else 2
                    beta_list.extend(
                        [
                            np.sqrt(
                                (self.k * self.n_co) ** 2
                                - (r / self.core_rad) ** 2
                            )
                            for r in roots
                        ]
                        * degeneracy
                    )
                    u_list.extend(roots * degeneracy)
                    w_list.extend(
                        [np.sqrt(self.V**2 - r**2) for r in roots]
                        * degeneracy
                    )
                    l_list.extend(
                        [x + 1 for x in range(roots_num)] * degeneracy
                    )
                    m_list.extend(
                        [self.m] * roots_num * degeneracy
                    )
                    self.num_modes += roots_num * degeneracy
                self.m += 1
        self.beta_arr = np.asarray(beta_list)
        self.u_arr = np.asarray(u_list)
        self.w_arr = np.asarray(w_list)
        self.m_arr = np.asarray(m_list)
        self.l_arr = np.asarray(l_list)

    def make_modes(self, r, num_modes=1):
        """Build the source's radial LP mode profiles."""
        if num_modes > self.num_modes:
            num_modes = self.num_modes
        num_modes = int(num_modes)
        idx = np.linspace(0, num_modes - 1, num_modes, dtype=int)
        m = self.m_arr[idx]
        u = self.u_arr[idx]
        w = self.w_arr[idx]
        r_tiled = r[:, None].repeat(num_modes, axis=1)
        R = r_tiled / self.core_rad
        self.modes = jv(m, u * R)
        idx = r >= self.core_rad
        self.modes[idx, :] = (jv(m, u) / kn(m, w)) * kn(
            m, w * R[idx, :]
        )

    def get_amplitude_distribution(self, std=None):
        """Calculate the source's normalized incoherent modal sum."""
        self.amplitude_distribution = np.abs(self.modes)
        self.amplitude_distribution /= np.sum(
            self.amplitude_distribution, axis=0
        )
        n_modes = self.modes.shape[0]
        if std is not None:
            if not isinstance(std, numbers.Number):
                raise ValueError(
                    "std in bessel_mode_solver.incoherent_sum"
                    + " Must be a number."
                )
            else:
                mode_idx = np.linspace(0, n_modes - 1, n_modes)
                scale = np.exp(-mode_idx**2 / std**2)
                self.amplitude_distribution = (
                    self.amplitude_distribution.T
                )
                self.amplitude_distribution *= scale
                self.amplitude_distribution = (
                    self.amplitude_distribution.T
                )
        self.amplitude_distribution = np.sum(
            self.amplitude_distribution, axis=1
        )
        self.amplitude_distribution /= np.sum(
            self.amplitude_distribution
        )
