"""Literal CPU Raman-response model from Cornell MMTools."""

from __future__ import annotations

import numpy as np

from ._octave_elementwise import real_exponential
from ._octave_rounding import sin
from ._step_arithmetic import ifft, total
from .fibre_building import _linspace


def _dimension(value):
    scalar = np.asarray(value).item()
    integer = int(scalar)
    if integer != scalar or integer < 0:
        raise ValueError(f"conversion of {scalar} to integer failed")
    return integer


def _real_if_real(values):
    """Octave drops an imaginary part only when it is exactly zero everywhere."""

    return values if np.any(values.imag) else values.real


def Raman_model(fiber, sim, Nt, dt):
    """Calculate Cornell's material-specific Raman response on the CPU."""

    fiber_out = dict(fiber)
    empty = np.empty((0, 0), dtype=float)
    point_count = _dimension(Nt)
    hb = np.zeros((point_count, 1), dtype=float)
    if not bool(np.asarray(sim["include_Raman"]).item()):
        return fiber_out, empty.copy(), empty.copy()

    scale = sim["cs"]["cs"]
    with np.errstate(divide="warn", invalid="warn"):
        shifted_time = (
            np.asarray(dt) / np.asarray(scale)
            * np.arange(point_count, dtype=float)
        ).reshape(-1, 1)
    if bool(np.asarray(sim["gpu_yes"]).item()):
        raise NotImplementedError(
            "Cornell Raman_model GPU transfers are outside the CPU profile"
        )

    material = fiber_out["material"]
    if material == "silica":
        fiber_out["fr"] = 0.245
        fa = 0.75
        fb = 0.21
        fc = 0.04
        t1 = 12.2e-3
        t2 = 32e-3
        tb = 96e-3
        ha_model = (
            (t1**2 + t2**2)
            / (t1 * t2**2)
            * real_exponential(-shifted_time / t2)
            * sin(shifted_time / t1)
        )
        hb_model = (
            (2 * tb - shifted_time) / tb**2
            * real_exponential(-shifted_time / tb)
        )
        ha = fa * ha_model
        hb = fc * ha_model + fb * hb_model
        include_anisotropic = True
    elif material == "chalcogenide":
        fiber_out["fr"] = 0.115
        t1 = 15.2e-3
        t2 = 230.5e-3
        ha = (
            (t1**2 + t2**2)
            / (t1 * t2**2)
            * real_exponential(-shifted_time / t2)
            * sin(shifted_time / t1)
        )
        include_anisotropic = False
    elif material == "ZBLAN":
        fiber_out["fr"] = 0.062
        a1 = 0.54e-13
        a2 = 0.25e-13
        v1 = 17.4
        v2 = 12.4
        w1 = 0.68
        w2 = 3.5
        omega = _linspace(0, 200, 4000)
        frequency = omega / 2 / np.pi
        gain = a1 * real_exponential(
            -(frequency - v1) ** 2 / (2 * w1**2)
        ) + a2 * real_exponential(
            -(frequency - v2) ** 2 / (2 * w2**2)
        )
        integral = np.zeros((point_count, 1), dtype=float)
        for index in range(point_count):
            values = gain * sin(omega * shifted_time[index, 0])
            integral[index, 0] = 0.5 * total(
                np.diff(omega) * (values[1:] + values[:-1]), axis=0
            )
        if np.size(fiber_out["n2"]) != 1:
            raise ValueError(
                "operator /: nonconformant arguments: fiber.n2 must be a scalar"
            )
        light_speed = 299792458
        pump_wavelength = 1060e-9
        ha = (
            light_speed
            / (
                fiber_out["fr"]
                * np.pi
                * fiber_out["n2"]
                * (2 * np.pi * light_speed / pump_wavelength)
            )
            * integral
        )
        include_anisotropic = False
    else:
        raise ValueError(
            "Raman model is implemented only for silica, chalcogenide, "
            "and ZBLAN for now."
        )

    with np.errstate(divide="warn", invalid="warn"):
        ha = ha / scale
        hb = hb / scale

    if include_anisotropic and bool(np.asarray(sim["scalar"]).item()):
        if np.asarray(sim["ellipticity"]).item() == 0:
            ha = ha + hb
        else:
            ha = ha + hb / 2
        include_anisotropic = False

    haw = _real_if_real(ifft(ha))
    hbw = _real_if_real(ifft(hb))
    haw = haw * np.asarray(Nt) * np.asarray(dt)
    hbw = hbw * np.asarray(Nt) * np.asarray(dt)
    haw = fiber_out["fr"] * haw
    hbw = fiber_out["fr"] * hbw
    if not include_anisotropic:
        hbw = empty.copy()
    return fiber_out, haw, hbw


__all__ = ["Raman_model"]
