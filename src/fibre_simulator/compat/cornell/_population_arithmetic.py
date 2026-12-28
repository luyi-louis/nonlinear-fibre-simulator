"""Private Cornell population arithmetic on the explicitly measured profiles.

See docs/contracts/cornell-population-arithmetic.md for the bounded contract.
These operations preserve historical results; they do not correct the model.
"""

import operator

import numpy as np

from ._octave_elementwise import real_power
from .srsk import _octave_multiply


def _real_if_possible(value):
    """Keep every axis; discard complex storage only if all imaginary parts vanish."""
    value = np.asarray(value)
    if np.iscomplexobj(value) and np.all(value.imag == 0):
        return value.real
    return value


def _native_sum(populations):
    """Accumulate the first axis from +0, one population after another.

    np.sum switches to eight partial sums from eight real terms on, or four
    complex ones, and rounds the total differently.
    """
    total = np.zeros((1,) + populations.shape[1:], dtype=populations.dtype)
    for index in range(populations.shape[0]):
        total = total + populations[index:index + 1]
    return total


def _multiply(left, right):
    """Reuse the measured SRSK complex product without changing real promotion."""
    if np.iscomplexobj(left) or np.iscomplexobj(right):
        return _octave_multiply(left, right)
    return left * right


def _square(value):
    """Preserve the measured complex square, including storage and signed zeros."""
    if not np.iscomplexobj(value):
        if np.asarray(value).dtype == np.float64:
            return real_power(value, 2)  # one element: the C library's pow
        return value**2
    value = np.asarray(value)
    result = _multiply(value, value)
    finite_real_input = (value.imag == 0) & np.isfinite(value.real)
    result.imag[finite_real_input] = 0.0
    return _real_if_possible(result)


def _add(left, right):
    """Copy the existing imaginary component in a mixed real/complex sum."""
    left, right = np.asarray(left), np.asarray(right)
    left_complex, right_complex = np.iscomplexobj(left), np.iscomplexobj(right)
    if left_complex == right_complex:
        return np.add(left, right)
    result = np.empty(np.broadcast_shapes(left.shape, right.shape),
                      dtype=np.result_type(left, right))
    result.real = np.add(np.real(left), np.real(right))
    result.imag = np.imag(left) if left_complex else np.imag(right)
    return result


def _subtract(left, right):
    """Preserve or negate the existing imaginary component of a mixed difference."""
    left, right = np.asarray(left), np.asarray(right)
    left_complex, right_complex = np.iscomplexobj(left), np.iscomplexobj(right)
    if left_complex == right_complex:
        return np.subtract(left, right)
    result = np.empty(np.broadcast_shapes(left.shape, right.shape),
                      dtype=np.result_type(left, right))
    result.real = np.subtract(np.real(left), np.real(right))
    result.imag = np.imag(left) if left_complex else np.negative(np.imag(right))
    return result


def _select_operators(N, N_total, A, Gamma, kijkl, R):
    """Choose once, after the population inputs have been prepared successfully."""
    if any(np.iscomplexobj(value) for value in (N, N_total, A, Gamma, kijkl, R)):
        return _multiply, _add, _subtract
    return operator.mul, operator.add, operator.sub
