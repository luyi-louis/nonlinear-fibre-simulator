"""Faithful GPL-3.0-or-later ``pyLaserPulse.grid`` compatibility subset."""

from __future__ import annotations

import os

import numpy as np
import scipy.constants as const

from . import exceptions as exc
from . import utils as utils


class grid:
    """Time-frequency grid compatible with the pinned constructor."""

    def __init__(self, lambda_c, lambda_lims, t_range, verbose=True):
        if lambda_c < min(lambda_lims) or lambda_c > max(lambda_lims):
            msg = "lambda_c must be within the range defined by lambda_lims"
            raise exc.GridDefinitionIncorrectError(msg)
        self.verbose = verbose

        self.lambda_c = lambda_c
        self.f_c = const.c / self.lambda_c
        self.omega_c = 2 * np.pi * self.f_c

        self.lambda_lims = lambda_lims
        self.lambda_max = max(lambda_lims)
        self.lambda_min = min(lambda_lims)
        self.t_range = t_range

        fmin = const.c / self.lambda_max
        fmax = const.c / self.lambda_min

        fmax_window = 1.1 * fmax

        f_lims = [fmin, fmax_window]
        omega_min = 2 * np.pi * fmin
        omega_max_window = 2 * np.pi * fmax_window

        f_lims = [f_lim - const.c / self.lambda_c for f_lim in f_lims]
        self.f_range = max(f_lims) - min(f_lims)
        self.dt = 1 / (2 * np.amax(f_lims))
        self.FFT_scale = ((2 * np.pi) ** 0.5) / self.dt

        self.points = int(2 ** (np.ceil(np.log2(t_range / self.dt))))
        self.midpoint = int(self.points / 2)
        self.t_range = self.dt * self.points

        axis = np.linspace(0, self.points - 1, self.points)
        self.time_window = (axis - self.points / 2) * self.dt

        self.dOmega = 2 * np.pi / self.t_range
        self.omega = (axis - self.points / 2) * self.dOmega
        self.omega_window = self.omega + self.omega_c
        self.omega_window_shift = np.fft.fftshift(self.omega_window)

        self.sim_idx = np.squeeze(
            np.where(
                (self.omega_window > omega_min)
                & (self.omega_window < omega_max_window)
            )
        )
        self.sim_idx_shift = np.squeeze(
            np.where(
                (self.omega_window_shift > omega_min)
                & (self.omega_window_shift < omega_max_window)
            )
        )
        self.sim_idx_mask = np.zeros((self.points), dtype=bool)
        self.sim_idx_mask[self.sim_idx] = True

        self.omega_window_crop = self.omega_window[self.sim_idx]
        self.omega_window_crop_shift = self.omega_window_shift[self.sim_idx]
        self.omega_crop = self.omega[self.sim_idx]
        self.sim_idx_midpoint = np.argmin(np.abs(self.omega_crop - 0))
        self.crop_points = len(self.sim_idx)

        self.df = self.dOmega / (2 * np.pi)
        self.f_window = self.omega_window / (2 * np.pi)
        self.f_window_crop = self.omega_window_crop / (2 * np.pi)
        self.f_range = self.f_window.max() - self.f_window.min()
        self.f_range_crop = self.f_window_crop.max() - self.f_window_crop.min()

        self.lambda_window = const.c / self.f_window
        self.lambda_window_crop = const.c / self.f_window_crop
        self.d_wl = np.gradient(-1 * self.lambda_window)
        self.d_wl_crop = np.gradient(-1 * self.lambda_window_crop)

        self.energy_window = const.h * self.f_window
        self.energy_window_shift = np.fft.fftshift(self.energy_window)
        self.energy_window_crop = const.h * self.f_window_crop
        self.energy_window_shift_crop = np.fft.fftshift(
            self.energy_window_crop
        )

        eps = 0.01
        self.gobbler = np.zeros((self.points))
        _mask = np.zeros((self.points), dtype=bool)
        _mask[(axis >= 1) & (axis < eps * self.points)] = True
        _riser = 1 / (
            1
            + np.exp(
                (eps * self.points / axis[_mask])
                - (
                    eps
                    * self.points
                    / (eps * self.points - axis[_mask])
                )
            )
        )
        _faller = _riser[::-1]
        self.gobbler[np.roll(_mask, self.sim_idx.min())] = _riser
        self.gobbler[
            self.sim_idx.max() - len(_faller) - 1 : self.sim_idx.max() - 1
        ] = _faller
        self.gobbler[
            self.sim_idx.min()
            + len(_riser) : self.sim_idx.max()
            - len(_faller)
        ] = 1
        self.gobbler = np.fft.fftshift(self.gobbler)

        self.wl_lims = [
            self.lambda_window_crop.min()
            if self.lambda_window_crop.min() > self.lambda_window.min()
            else self.lambda_window.min(),
            self.lambda_window_crop.max()
            if self.lambda_window_crop.max() < self.lambda_window.max()
            else self.lambda_window.max(),
        ]

        if self.verbose:
            infostring = "\nGrid parameters:"
            infostring += "\n" + "-" * len(infostring)
            infostring += "\n\tGrid points: %d" % self.points
            infostring += "\n\tTemporal resolution: %.3f fs" % (
                1e15 * self.dt
            )
            infostring += "\n\tTime range: %.3f ps" % (1e12 * self.t_range)
            infostring += "\n\tFrequency resolution: %.3f THz" % (
                1e-12 * self.df
            )
            infostring += "\n\tCentral frequency: %.3f THz" % (
                1e-12 * self.omega_c / (2 * np.pi)
            )

            infostring += "\n\tSimulation"
            infostring += "\n\t\tFrequency limits: " + "%.3f THz to %.3f THz" % (
                1e-12 * self.f_window.min(),
                1e-12 * self.f_window.max(),
            )
            infostring += "\n\t\tFrequency range: %.3f THz" % (
                1e-12 * (self.f_window.max() - self.f_window.min())
            )
            infostring += "\n\t\tWavelength limits: " + "%.3f nm to %.3f nm" % (
                1e9 * self.lambda_window.min(),
                1e9 * self.lambda_window.max(),
            )

            infostring += "\n\tVisuals"
            infostring += "\n\t\tFrequency limits: " + "%.3f THz to %.3f THz" % (
                1e-12 * omega_min / (2 * np.pi),
                1e-12 * omega_max_window / (2 * np.pi),
            )
            infostring += "\n\t\tWavelength limits: " + "%.3f nm to %.3f nm" % (
                2e9 * np.pi * const.c / omega_max_window,
                2e9 * np.pi * const.c / omega_min,
            )
            print(infostring)

    def save(self, directory):
        """Save the information required to reconstruct the grid."""
        np.savez(
            directory + "grid.npz",
            lambda_c=self.lambda_c,
            lambda_lims=self.lambda_lims,
            t_range=self.t_range,
        )


class grid_from_pyLaserPulse_simulation(grid):
    """Reconstruct a grid from a pyLaserPulse simulation directory."""

    def __init__(self, data_directory):
        if not data_directory.endswith(os.sep):
            grid_data = np.load(data_directory + os.sep + "grid.npz")
        else:
            grid_data = np.load(data_directory + "grid.npz")
        super().__init__(
            grid_data["lambda_c"],
            grid_data["lambda_lims"],
            grid_data["t_range"],
        )


class _legacy_grid:
    """Historical pre-June-2026 time-frequency grid."""

    def __init__(self, points, lambda_c, lambda_max):
        self.points = points
        self.midpoint = int(self.points / 2)
        axis = np.linspace(
            -1 * self.midpoint,
            (self.points - 1) / 2,
            self.points,
        )
        self.lambda_c = lambda_c
        self.lambda_max = lambda_max
        self.omega_c = 2 * np.pi * const.c / self.lambda_c
        self.f_c = self.omega_c / (2 * np.pi)

        self.f_range = 2 * (
            const.c / self.lambda_c - const.c / self.lambda_max
        )
        self.df = self.f_range / self.points
        self.dOmega = 2 * np.pi * self.df
        self.t_range = 1 / self.df
        self.dt = self.t_range / self.points
        self.time_window = self.dt * axis
        self.omega = self.dOmega * axis
        self.omega_window = self.omega_c + self.omega
        self.omega_window_shift = utils.fftshift(self.omega_window)
        self.f_window = self.omega_window / (2 * np.pi)
        self.lambda_window = const.c / self.f_window
        self.lambda_min = self.lambda_window.min()
        self.d_wl = np.gradient(-1 * self.lambda_window)
        self.energy_window = const.h * self.f_window
        self.energy_window_shift = utils.fftshift(self.energy_window)

        self.FFT_scale = ((2 * np.pi) ** 0.5) / self.dt

    def save(self, directory):
        """Save the information required to reconstruct a historical grid."""
        np.savez(
            directory + "grid.npz",
            points=self.points,
            lambda_c=self.lambda_c,
            lambda_max=self.lambda_max,
        )


class _legacy_grid_from_pyLaserPulse_simulation(grid):
    """Historical loader retaining its original modern-grid parent."""

    def __init__(self, data_directory):
        if not data_directory.endswith(os.sep):
            grid_data = np.load(data_directory + os.sep + "grid.npz")
        else:
            grid_data = np.load(data_directory + "grid.npz")
        super().__init__(
            grid_data["points"],
            grid_data["lambda_c"],
            grid_data["lambda_max"],
        )


__all__ = ["grid", "grid_from_pyLaserPulse_simulation"]
