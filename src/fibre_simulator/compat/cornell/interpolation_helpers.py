"""Literal CPU interpolation helper from Cornell MMTools."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator


def _pchip(indices, values, query):
    if query.size == 0:
        return np.empty(0, dtype=np.asarray(values).dtype)
    indices = np.asarray(indices, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        dtype = np.complex128 if np.iscomplexobj(values) else np.float64
        return np.full(query.shape, np.nan, dtype=dtype)
    if np.iscomplexobj(values):
        real = PchipInterpolator(
            indices, np.real(values), extrapolate=False
        )(query)
        imaginary = PchipInterpolator(
            indices, np.imag(values), extrapolate=False
        )(query)
        return real + 1j * imaginary
    return PchipInterpolator(indices, values, extrapolate=False)(query)


def _column_view(array):
    if array.ndim == 0:
        return array.reshape(1, 1), ()
    if array.ndim == 1:
        return array.reshape(1, array.size), array.shape
    columns = int(np.prod(array.shape[1:], dtype=int))
    return array.reshape(array.shape[0], columns, order="F"), array.shape


def _restore_shape(columns, shape):
    if shape == ():
        return columns.reshape(())
    return columns.reshape(shape, order="F")


def remove_zeros(input_matrix):
    """Interpolate exact zeros columnwise with Cornell's PCHIP rules."""

    if hasattr(input_matrix, "__cuda_array_interface__"):
        raise NotImplementedError(
            "Cornell remove_zeros GPU arrays are outside the CPU profile"
        )

    original = np.asarray(input_matrix)
    if original.size == 0:
        dimensions = "x".join(str(value) for value in original.shape)
        raise ValueError(
            "input_matrix(1): out of bound 0 "
            f"(dimensions are {dimensions})"
        )
    output = np.array(original, copy=True, order="F")
    columns, shape = _column_view(output)
    columns = np.array(columns, copy=True, order="F")
    first_is_real = bool(np.isreal(original.reshape(-1, order="F")[0]))

    for index in range(columns.shape[1]):
        column = columns[:, index]
        with np.errstate(all="ignore"):
            maximum = np.fmax.reduce(np.abs(column))
        if maximum == 0:
            continue

        zero_mask = column == 0
        zero_indices = np.flatnonzero(zero_mask)
        nonzero_indices = np.flatnonzero(~zero_mask)
        if nonzero_indices.size > 1:
            if np.issubdtype(column.dtype, np.integer) and not np.issubdtype(
                column.dtype, np.bool_
            ):
                raise TypeError(
                    "binary operator '/' not implemented for "
                    f"'{column.dtype.name} matrix' by 'matrix' operations"
                )
            with np.errstate(all="ignore"):
                interpolated = _pchip(
                    nonzero_indices + 1,
                    column[~zero_mask],
                    zero_indices + 1,
                )
            if np.issubdtype(column.dtype, np.bool_):
                warnings.warn(
                    "value not equal to 1 or 0 converted to logical 1",
                    RuntimeWarning,
                    stacklevel=2,
                )
            columns[zero_indices, index] = interpolated

        remaining_zero = columns[:, index] == 0
        with np.errstate(all="ignore"):
            epsilon = np.spacing(maximum)
        if not first_is_real:
            epsilon = complex(epsilon)
        columns[remaining_zero, index] = epsilon

    return np.array(_restore_shape(columns, shape), copy=True, order="K")


__all__ = ["remove_zeros"]
