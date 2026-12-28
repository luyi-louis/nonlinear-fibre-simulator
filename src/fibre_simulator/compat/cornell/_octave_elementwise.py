"""Real powers and exponentials rounded as GNU Octave rounds them.

NumPy's vector loops for ``power`` and ``exp`` return another last bit than the
C library for a sizeable share of doubles, even for a plain square.  Octave
calls the C library, or multiplies for the exponents two and three.  The gap is
one unit in the last place; it matters where the source subtracts nearly equal
numbers next, as ``sqrt(1 - mult_factor.^2)`` does.
"""

import math

import numpy as np


def _c_power(base, exponent):
    try:
        return math.pow(base, exponent)
    except (OverflowError, ValueError):
        with np.errstate(all="ignore"):
            return float(np.power(np.float64(base), np.float64(exponent)))


def _c_exponential(value):
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _elementwise(function, *values):
    result = np.frompyfunc(function, len(values), 1)(*values)
    return np.asarray(result, dtype=np.float64)


def real_power(base, exponent):
    """``base.^exponent`` for real doubles and an exponent giving real results."""

    base, exponent = np.asarray(base, dtype=np.float64), float(exponent)
    if base.size != 1:
        if exponent == 2:
            return base * base
        if exponent == 3:
            return base * base * base
        if exponent == -1:
            return 1 / base
    return _elementwise(_c_power, base, exponent)


def stored(values):
    """Octave drops an imaginary part only when it is exactly zero everywhere."""

    values = np.asarray(values)
    if np.iscomplexobj(values) and not np.any(values.imag):
        return values.real
    return values


def real_exponential(values):
    """``exp(values)`` for real doubles; other types keep NumPy's function."""

    values = np.asarray(values)
    if values.dtype != np.float64:
        return np.exp(values)
    return _elementwise(_c_exponential, values)
