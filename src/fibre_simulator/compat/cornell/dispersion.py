"""Literal CPU dispersion operator from Cornell MMTools."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
import warnings

import numpy as np

from ._octave_elementwise import _c_power
from ._step_arithmetic import ifft, power, total
from .fibre_building import _centred_polyfit


_BETAS_IDENTIFIER = "GMMNLSE_propagate:betasError"
_BETAS_MESSAGE = (
    '"fiber.betas" can only have the size of (Nt,num_modes) or '
    '(num_Taylor_series_coeff,num_modes),\n'
    "where num_Taylor_series_coeff<20."
)

_POLYFIT_MESSAGE = (
    "polyfit: degree of polynomial N is >= number of data points; "
    "solution is not unique"
)


class _BetasError(ValueError):
    identifier = _BETAS_IDENTIFIER


def _matrix(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _scalar(value):
    return np.asarray(value).item()


def _octave_colon_indices(length, value):
    scalar = _scalar(value)
    values = np.arange(1, length + 1, scalar, dtype=float)
    if np.any(values != np.floor(values)):
        warnings.warn("non-integer range used as index", RuntimeWarning)
    return np.floor(values + 0.5).astype(np.intp) - 1


def _frequency_fit(betas, Omega, fields, dt):
    shifted_omega = np.fft.fftshift(_matrix(Omega), axes=0)
    # The band has strict limits: sums run in order, as in the source.
    spectrum = np.cumsum(
        power(np.fft.fftshift(ifft(_matrix(fields)), axes=0)),
        axis=1,
    )[:, -1:]
    omega0 = (
        np.cumsum(shifted_omega * spectrum)[-1] / np.cumsum(spectrum)[-1]
    )
    omega_range = 2 * np.pi / np.asarray(dt)
    selected = (
        (shifted_omega > omega0 - omega_range / 5)
        & (shifted_omega < omega0 + omega_range / 5)
    ).reshape(-1, order="F")
    count = int(np.sum(selected))
    if count < 2:
        # No spread to scale the axis with: Octave warns and carries on.
        warnings.warn(_POLYFIT_MESSAGE, RuntimeWarning, stacklevel=3)
        return np.full((2, 1), np.nan)
    order = max(2, min(7, count - 1))
    x = shifted_omega.reshape(-1, order="F")[selected]
    y = np.real(betas[:, 0]).reshape(-1, order="F")[selected]
    coefficients, mean, deviation = _centred_polyfit(x, y, order)
    coefficients = coefficients[:, 0]
    reference = np.asarray(
        [
            coefficients[-1] - coefficients[-2] * mean / deviation,
            coefficients[-2] / deviation,
        ]
    ).reshape(2, 1)
    return reference


def calc_D_op(fiber, sim, Nt, dt, Omega, fields):
    """Compute Cornell's frequency-domain dispersion operator on the CPU."""

    if not isinstance(fiber, Mapping):
        raise TypeError('"fiber" must be a structure mapping.')
    if not isinstance(sim, Mapping):
        raise TypeError('"sim" must be a structure mapping.')

    fiber_work = copy.deepcopy(dict(fiber))
    sim_out = copy.deepcopy(dict(sim))
    point_count = _scalar(Nt)
    scale = _scalar(sim_out["cs"]["cs"])
    betas = _matrix(fiber_work["betas"])

    if scale > 1 and any(size >= point_count for size in betas.shape):
        betas = betas[_octave_colon_indices(betas.shape[0], scale), ...]

    if any(size == point_count for size in betas.shape):
        if betas.shape[1] == point_count:
            betas = betas.T
        if "betas" not in sim_out:
            if not np.any(np.asarray(fields)):
                sim_out["betas"] = np.zeros((2, 1), dtype=float)
            else:
                sim_out["betas"] = _frequency_fit(
                    betas, Omega, fields, dt
                )
        reference = np.asarray(sim_out["betas"]).reshape(-1, order="F")
        omega = _matrix(Omega)
        dispersion = 1j * (
            np.fft.ifftshift(betas, axes=0)
            - (reference[0] + reference[1] * omega)
        )
    elif betas.shape[0] < 20:
        if "betas" not in sim_out:
            sim_out["betas"] = np.real(betas[[0, 1], 0]).reshape(2, 1)
        reference = np.asarray(sim_out["betas"]).reshape(-1, order="F")
        local_betas = np.array(betas, copy=True)
        local_betas[[0, 1], :] = (
            local_betas[[0, 1], :] - reference[:2].reshape(2, 1)
        )
        omega = _matrix(Omega)
        use_single = (
            local_betas.dtype in (np.dtype("float32"), np.dtype("complex64"))
            or omega.dtype in (np.dtype("float32"), np.dtype("complex64"))
        )
        real_dtype = np.float32 if use_single else np.float64
        complex_dtype = np.complex64 if use_single else np.complex128
        orders = np.arange(local_betas.shape[0], dtype=real_dtype)
        factorials = np.asarray(
            [math.factorial(int(order)) for order in orders], dtype=real_dtype
        )
        power_dtype = complex_dtype if np.iscomplexobj(omega) else real_dtype
        omega_for_power = omega.astype(power_dtype, copy=False)
        bases, exponents = (
            omega_for_power[:, :, np.newaxis], orders.reshape(1, 1, -1)
        )
        if power_dtype is np.float64:
            powers = np.frompyfunc(_c_power, 2, 1)(bases, exponents).astype(float)
        else:
            powers = bases**exponents
        coefficients = local_betas.T.reshape(
            1, local_betas.shape[1], local_betas.shape[0]
        )
        dispersion = total(
            np.asarray(1j, dtype=complex_dtype)
            / factorials.reshape(1, 1, -1)
            * coefficients
            * powers,
            axis=2,
        )
    else:
        raise _BetasError(_BETAS_MESSAGE)

    if scale > 1:
        dispersion = dispersion / scale
    if np.iscomplexobj(dispersion) and not np.any(dispersion.imag):
        # Without dispersion, betas = [0; 0], Octave stores real zeros.
        dispersion = dispersion.real
    return dispersion, sim_out


__all__ = ["calc_D_op"]
