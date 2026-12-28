"""Literal port of Cornell's population nonlinear coefficient table."""

from __future__ import annotations

import warnings

import numpy as np


_MATRIX_POWER_MESSAGE = (
    "matrix power requires a square array; the native source uses ^, not .^"
)


def _medium_value(value):
    array = np.asarray(value)
    if array.size == 1:
        scalar = array.reshape(-1)[0]
        if isinstance(scalar, bytes):
            return scalar.decode()
        if isinstance(scalar, np.str_):
            return str(scalar)
        return scalar.item() if isinstance(scalar, np.generic) else scalar
    if array.dtype.kind in "US":
        return "".join(array.reshape(-1).astype(str).tolist())
    return array


def _matlab_matrix(value):
    array = np.asarray(value)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(1, array.size)
    if array.dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return array.copy()
    if np.iscomplexobj(array):
        return array.astype(np.complex128, copy=True)
    return array.astype(np.float64, copy=True)


def _real_dtype(array):
    return np.float32 if array.dtype in (np.float32, np.complex64) else np.float64


def _constant(value, array):
    return np.asarray(value, dtype=_real_dtype(array))


def _matrix_square(array):
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(_MATRIX_POWER_MESSAGE)
    return np.matmul(array, array)


def _right_divide(numerator, denominator):
    if numerator.shape == (1, 1):
        with np.errstate(all="ignore"):
            return np.divide(numerator, denominator)
    rank = np.linalg.matrix_rank(denominator)
    if rank < denominator.shape[0]:
        warnings.warn(
            "matrix singular to machine precision",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.matmul(numerator, np.linalg.pinv(denominator))
    return np.linalg.solve(denominator.T, numerator.T).T


def _tm_coefficients(doped_wt):
    if doped_wt is None:
        raise NameError("doped_wt is undefined for Tm")
    weight = _matlab_matrix(doped_wt)
    squared = _matrix_square(weight)
    denominator = squared + _constant(4.3**2, weight)
    factor = _right_divide(squared, denominator)

    k3101 = _constant(2.8e-22, weight) * factor
    k1310 = _constant(0.084, weight) * k3101
    k2101 = _constant(1.089e-22, weight) * factor
    k1012 = _constant(0.5, weight) * k2101
    k5203 = _constant(1.56e-23, weight) * factor
    k5631 = _constant(9.33e-23, weight) * factor
    k5751 = _constant(1.87e-23, weight) * factor
    k5313 = _constant(2.49e-23, weight) * factor
    coefficients = np.concatenate(
        (k3101, k1310, k2101, k1012, k5203, k5631, k5751, k5313),
        axis=1,
    )
    return coefficients * _constant(1e18, weight)


def population_nonlinear_terms(gain_medium, doped_wt=None):
    """Return Cornell's historical nonlinear population coefficients."""

    medium = _medium_value(gain_medium)
    if medium == "Er":
        coefficients = np.asarray((0.6e-23, 0.2e-23, 0.38e-23, 1.55e-23))
        return (coefficients * 1e18).reshape(1, 4)
    if medium == "Nd":
        coefficients = np.asarray(
            (
                39.2e-24,
                (53.2 + 15.1) * 1e-24,
                (46.1 + 16.3) * 1e-24,
                (59.8 + 1.3) * 1e-24,
                5.6e-24,
            )
        )
        return (coefficients * 1e18).reshape(1, 5)
    if medium == "Tm":
        return np.asarray(_tm_coefficients(doped_wt)).copy()
    if medium == "Ho":
        coefficients = np.asarray((2e-24, 4e-23, 7.8e-22, 2.3e-24))
        return (coefficients * 1e18).reshape(1, 4)
    raise UnboundLocalError(
        f"output is undefined for gain medium {medium!r}"
    )


__all__ = ["population_nonlinear_terms"]
