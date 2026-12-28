"""Sums and moduli rounded as GNU Octave rounds them, for Cornell's late helpers.

Contract: docs/contracts/cornell-late-helpers.md.
"""

from __future__ import annotations

import ctypes

import numpy as np

from . import _octave_rounding as rounding


class LateHelperError(ValueError):
    """An error raised by the source itself, with its MATLAB identifier."""

    def __init__(self, identifier, message):
        super().__init__(message)
        self.identifier = identifier


def matrix(value):
    """View a value with at least two axes; a flat sequence is a row."""

    array = np.asarray(value)
    if array.ndim < 2:
        array = array.reshape(1, -1)
    if array.dtype.kind in "biu":
        array = array.astype(np.float64)
    return array


def pages(value):
    """View a value with at least three axes."""

    array = matrix(value)
    return array.reshape(array.shape + (1,) * (3 - array.ndim))


def modulus(values):
    """``abs``: the C library's hypot, not NumPy's vector loop."""

    values = np.asarray(values)
    if np.iscomplexobj(values):
        return np.hypot(values.real, values.imag)
    return np.abs(values)


def power(values):
    """``abs(values).^2``."""

    size = modulus(values)
    return size * size


def total(values, axis):
    """``sum(values, axis)``: one term after another, from zero."""

    values = np.asarray(values)
    if values.shape[axis] == 0:
        return np.sum(values, axis=axis, keepdims=True)
    summed = np.add.accumulate(values, axis=axis)
    return np.take(summed, [-1], axis=axis) + 0.0


def trapezium(values, axis=0, abscissae=None):
    """``trapz`` along one axis, on unit steps or on given abscissae."""

    values = np.moveaxis(np.asarray(values), axis, 0)
    pairs = values[1:] + values[:-1]
    if abscissae is not None:
        steps = np.diff(np.asarray(abscissae).reshape(-1, order="F"))
        pairs = steps.reshape((-1,) + (1,) * (values.ndim - 1)) * pairs
    return np.moveaxis(0.5 * total(pairs, 0), 0, axis)


def column_ifft(values):
    """``ifft(values, [], 1)`` of a whole array, by one FFTW plan as Octave.

    One plan for all columns rounds some of them otherwise than one plan each.
    Without FFTW, NumPy: a few last bits differ.
    """

    values = np.asarray(values)
    count = values.shape[0]
    tools = rounding._fftw()
    if tools is None or not values.size:
        return np.fft.ifft(values, axis=0)
    library, threads = tools
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    in_place = not (np.iscomplexobj(values) and np.any(values.imag))
    with rounding._LOCK:
        plan_many = library.fftw_plan_many_dft
        plan_many.restype = pointer
        plan_many.argtypes = [
            integer, pointer, integer, pointer, pointer, integer, integer,
            pointer, pointer, integer, integer, integer, ctypes.c_uint,
        ]
        source = library.fftw_malloc(16 * values.size)
        target = source if in_place else library.fftw_malloc(16 * values.size)
        try:
            if not source or not target:
                raise MemoryError("FFTW buffer allocation failed")
            threads.fftw_plan_with_nthreads(rounding.FFTW_THREADS)
            plan = plan_many(
                1, ctypes.byref(integer(count)), values.size // count,
                source, None, 1, count, target, None, 1, count,
                rounding._BACKWARD, rounding._ESTIMATE,
            )
            if not plan:
                raise RuntimeError("FFTW plan creation failed")

            def view(address):
                doubles = ctypes.cast(address, ctypes.POINTER(ctypes.c_double))
                return np.ctypeslib.as_array(doubles, shape=(2 * values.size,))

            view(source).view(np.complex128)[:] = values.reshape(-1, order="F")
            library.fftw_execute(plan)
            library.fftw_destroy_plan(plan)
            result = view(target) / count
        finally:
            for buffer in {source, target}:
                library.fftw_free(buffer)
    return result.view(np.complex128).reshape(values.shape, order="F")
