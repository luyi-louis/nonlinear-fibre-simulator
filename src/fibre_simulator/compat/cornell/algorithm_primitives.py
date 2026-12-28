"""Literal small algorithm primitives from Cornell MMTools."""

from __future__ import annotations

import math

import numpy as np

from ._octave_elementwise import real_exponential, real_power
from ._step_arithmetic import total
from .fibre_building import _linspace


def _scalar(value):
    return np.asarray(value).item()


def create_damped_freq_window(Nt):
    """Create Cornell's asymmetric steep super-Gaussian FFT window."""

    input_array = np.asarray(Nt)
    raw_points = input_array.item()
    if not np.isfinite(raw_points):
        raise ValueError("non-finite range bound")
    point_count = max(int(np.floor(raw_points)), 0)
    dtype = np.float32 if input_array.dtype == np.dtype("float32") else np.float64
    frequency = np.arange(1, point_count + 1, dtype=dtype).reshape(-1, 1)
    frequency = np.fft.ifftshift(frequency, axes=0)
    center = dtype(np.floor(dtype(raw_points) / dtype(2)) + dtype(1))
    width_fwhm = dtype(raw_points) * dtype(0.85)
    width = width_fwhm / (dtype(2) * np.sqrt(dtype(np.log(dtype(2)))))
    if dtype is np.float64:
        # The C library's power and exponential, as in the source.
        damped = real_power(real_exponential(
            -real_power(frequency - center, 40)
            / (2 * real_power(width, 40).item())
        ), 20)
    else:
        exponent = dtype(40)
        damped = np.exp(
            -((frequency - center) ** exponent) / (dtype(2) * width**exponent)
        ) ** dtype(20)
    if center < 1:
        raise IndexError("subscripts must be positive integers")
    start = int(center) - 1
    damped[start:, :] = dtype(1)
    return damped


def _adams_moulton_coeff(order):
    x = _linspace(0.0, 1.0, 1000).reshape(-1, 1)
    coefficients = np.zeros(order + 1, dtype=float)
    for j in range(order + 1):
        indices = np.asarray([i for i in range(order + 1) if i != j])
        integrand = np.multiply.accumulate(
            x + indices.reshape(1, -1) - 1, axis=1
        )[:, -1]
        pairs = np.diff(x[:, 0]) * (integrand[1:] + integrand[:-1])
        coefficients[order - j] = (
            (-1) ** j
            / math.factorial(j)
            / math.factorial(order - j)
            * (0.5 * total(pairs, axis=0))
        )
    return coefficients


def MPA_AM_coeff(M):
    """Return Cornell's cumulatively stacked Adams–Moulton coefficients."""

    raw_order = _scalar(M)
    dimension = raw_order + 1
    if not np.isfinite(dimension) or int(dimension) != dimension:
        raise ValueError(f"conversion of {dimension} to integer failed")
    dimension = int(dimension)
    dimension = max(dimension, 0)
    coefficients = np.zeros((dimension, dimension), dtype=float)
    loop_count = max(int(np.floor(raw_order)), 0)
    for order in range(1, loop_count + 1):
        row = _adams_moulton_coeff(order)
        coefficients[order, : order + 1] = (
            coefficients[order - 1, : order + 1] + row
        )
    return coefficients[1:, :]


__all__ = ["MPA_AM_coeff", "create_damped_freq_window"]
