"""Faithful model construction and propagation from pinned ``gnlse-python``.

The absent pyFFTW and tqdm dependencies are represented by the bounded NumPy
and silent-progress adapters contracted in ``docs/contracts/gnlse-run.md``.
"""

from __future__ import annotations

import numpy as np
import scipy.integrate

from .constants import c
from .import_export import read_mat, write_mat


class _NumpyFFTWPlan:
    def __init__(self, input_array, output_array, direction=None):
        self.input_array = input_array
        self.output_array = output_array
        self.direction = direction

    def __call__(self):
        if self.direction == "FFTW_BACKWARD":
            self.output_array[:] = np.fft.ifft(self.input_array)
        else:
            self.output_array[:] = np.fft.fft(self.input_array)
        return self.output_array


class _NumpyFFTWBackend:
    @staticmethod
    def empty_aligned(size, dtype):
        return np.empty(size, dtype=dtype)

    @staticmethod
    def FFTW(input_array, output_array, direction=None):
        return _NumpyFFTWPlan(input_array, output_array, direction)


class _SilentProgressBar:
    def __init__(self, total, unit):
        self.total = total
        self.unit = unit
        self.n = 0

    def update(self, amount):
        del amount

    def close(self):
        pass


class _SilentProgressBackend:
    @staticmethod
    def tqdm(total, unit):
        return _SilentProgressBar(total, unit)


_fft_backend = _NumpyFFTWBackend()
_progress_backend = _SilentProgressBackend()


class GNLSESetup:
    """Native configuration container, including all default values."""

    def __init__(self):
        self.resolution = None
        self.time_window = None
        self.wavelength = None
        self.fiber_length = None

        self.z_saves = 200
        self.nonlinearity = 0
        self.pulse_model = None
        self.dispersion_model = None
        self.raman_model = None
        self.self_steepening = False

        self.rtol = 1e-3
        self.atol = 1e-4
        self.method = "RK45"


class Solution:
    """Native solution container."""

    def __init__(
        self,
        t=None,
        W=None,
        w_0=None,
        Z=None,
        At=None,
        AW=None,
        Aty=None,
        AWy=None,
    ):
        self.t = t
        self.W = W
        self.w_0 = w_0
        self.Z = Z
        self.At = At
        self.AW = AW

    def to_file(self, path):
        data = {
            "t": self.t,
            "W": self.W,
            "Z": self.Z,
            "At": self.At,
            "AW": self.AW,
        }
        write_mat(data, path)

    def from_file(self, path):
        data = read_mat(path)
        self.t = data["t"]
        self.W = data["W"]
        self.Z = data["Z"]
        self.At = data["At"]
        self.AW = data["AW"]


class GNLSE:
    """Construct and integrate the native grids and operators."""

    def __init__(self, setup):
        if not isinstance(setup, GNLSESetup):
            raise TypeError("setup is not an instance of GNLSESetup")

        if setup.resolution is None:
            raise ValueError("'resolution' not set")
        if setup.time_window is None:
            raise ValueError("'time_window' not set")
        if setup.wavelength is None:
            raise ValueError("'wavelength' not set")
        if setup.fiber_length is None:
            raise ValueError("'fiber_length' not set")
        if setup.pulse_model is None:
            raise ValueError("'pulse_model' not set")

        self.fiber_length = setup.fiber_length
        self.z_saves = setup.z_saves
        self.rtol = setup.rtol
        self.atol = setup.atol
        self.method = setup.method
        self.N = setup.resolution

        self.t = np.linspace(
            -setup.time_window / 2,
            setup.time_window / 2,
            self.N,
        )

        self.V = (
            2
            * np.pi
            * np.arange(-self.N / 2, self.N / 2)
            / (self.N * (self.t[1] - self.t[0]))
        )
        self.w_0 = (2.0 * np.pi * c) / setup.wavelength
        self.Omega = self.V + self.w_0

        if setup.self_steepening and np.abs(self.w_0) > np.finfo(float).eps:
            W = self.V + self.w_0
        else:
            W = np.full(self.V.shape, self.w_0)
        self.W = np.fft.fftshift(W)

        if hasattr(setup.nonlinearity, "gamma"):
            gamma, self.scale = setup.nonlinearity.gamma(self.V)
            self.gamma = gamma / self.w_0
            self.gamma = np.fft.fftshift(self.gamma)
            self.scale = np.fft.fftshift(self.scale)
        else:
            self.gamma = setup.nonlinearity / self.w_0
            self.scale = 1

        self.RW = None
        if setup.raman_model:
            self.fr, RT = setup.raman_model(self.t)
            if np.abs(self.fr) < np.finfo(float).eps:
                self.RW = None
            else:
                self.RW = self.N * np.fft.ifft(
                    np.fft.fftshift(np.transpose(RT))
                )

        if setup.dispersion_model:
            self.D = setup.dispersion_model.D(self.V)
        else:
            self.D = np.zeros(self.V.shape)

        if hasattr(setup.pulse_model, "A"):
            self.A = setup.pulse_model.A(self.t)
        else:
            self.A = setup.pulse_model

    def run(self):
        dt = self.t[1] - self.t[0]
        self.D = np.fft.fftshift(self.D)
        x = _fft_backend.empty_aligned(self.N, dtype="complex128")
        X = _fft_backend.empty_aligned(self.N, dtype="complex128")
        plan_forward = _fft_backend.FFTW(x, X)
        plan_inverse = _fft_backend.FFTW(
            X, x, direction="FFTW_BACKWARD"
        )

        progress_bar = _progress_backend.tqdm(
            total=self.fiber_length, unit="m"
        )

        def rhs(z, AW):
            progress_bar.n = round(z, 3)
            progress_bar.update(0)

            x[:] = AW * np.exp(self.D * z)
            At = plan_forward().copy()
            IT = np.abs(At) ** 2

            if self.RW is not None:
                X[:] = IT
                plan_inverse()
                x[:] *= self.RW
                plan_forward()
                RS = dt * self.fr * X
                X[:] = At * ((1 - self.fr) * IT + RS)
                M = plan_inverse()
            else:
                X[:] = At * IT
                M = plan_inverse()

            rv = (
                1j
                * self.gamma
                * self.W
                * M
                * np.exp(-self.D * z)
            )

            return rv

        Z = np.linspace(0, self.fiber_length, self.z_saves)
        solution = scipy.integrate.solve_ivp(
            rhs,
            t_span=(0, self.fiber_length),
            y0=np.fft.ifft(self.A) * self.scale,
            t_eval=Z,
            rtol=self.rtol,
            atol=self.atol,
            method=self.method,
        )
        AW = solution.y.T

        progress_bar.close()

        At = np.zeros(AW.shape, dtype=AW.dtype)
        for i in range(len(AW[:, 0])):
            AW[i, :] *= np.exp(np.transpose(self.D) * Z[i]) / self.scale
            At[i, :] = np.fft.fft(AW[i, :])
            AW[i, :] = np.fft.fftshift(AW[i, :]) * self.N * dt

        return Solution(self.t, self.Omega, self.w_0, Z, At, AW)


__all__ = ["GNLSE", "GNLSESetup", "Solution"]
