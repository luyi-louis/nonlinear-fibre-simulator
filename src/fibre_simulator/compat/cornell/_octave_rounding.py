"""Column arithmetic rounded as GNU Octave 8.4 rounds it.

A search such as ``fminsearch`` compares nearly equal numbers: near an optimum
the last bit of the objective decides the next point.  NumPy's vector loops for
``tan``, ``arcsin``, ``arctan``, ``arctan2``, ``abs`` and the complex product,
and its FFT, end on another last bit than the C library and FFTW that Octave
calls.  Each function below makes the same calls as Octave.

FFTW is an optional system library.  Without it the transforms fall back on
NumPy, with a warning: a flat or many-peaked search may end elsewhere.
Private; arrays are one-dimensional.
"""

from __future__ import annotations

import ctypes
from ctypes.util import find_library
from functools import lru_cache
import math
from threading import RLock
import warnings

import numpy as np


FFTW_THREADS = 3  # Octave caps its own FFTW at three threads
NO_FFTW = ("the FFTW 3 library is not installed: NumPy's transform replaces it, and the search can end "
           "on another distance than under Octave")
_ESTIMATE, _FORWARD, _BACKWARD = 64, -1, 1  # fftw3.h
_LOCK = RLock()


def _elementwise(function, fallback):
    vectorised = np.frompyfunc(function, 1, 1)

    def apply(values):
        values = np.asarray(values)
        if np.iscomplexobj(values):
            return fallback(values)  # NumPy calls the complex functions of the C library
        finite = np.isfinite(values)
        if np.all(finite):
            return np.asarray(vectorised(values), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            result = np.asarray(fallback(values), dtype=np.float64)
        result[finite] = vectorised(values[finite]).astype(np.float64)
        return result

    return apply


sin = _elementwise(math.sin, np.sin)
cos = _elementwise(math.cos, np.cos)
tan = _elementwise(math.tan, np.tan)
atan = _elementwise(math.atan, np.arctan)
_asin = _elementwise(math.asin, np.arcsin)
_atan2 = np.frompyfunc(math.atan2, 2, 1)


def sec(values):
    return 1 / cos(values)


def cot(values):
    with np.errstate(divide="ignore"):
        return 1 / tan(values)


def csc(values):
    with np.errstate(divide="ignore"):
        return 1 / sin(values)


def _complex_asin(values):
    """Octave's branch cut: the conjugate of the C function on the real axis beyond 1."""
    angles = np.arcsin(values)
    return np.where((values.imag == 0) & (values.real > 1), np.conj(angles), angles)


def asin(values):
    """``asin`` of real or complex numbers: complex only beyond [-1, 1]."""
    values = np.asarray(values)
    if np.iscomplexobj(values):
        return narrowed(_complex_asin(values))
    inside = np.abs(values) <= 1
    if np.all(inside):
        return _asin(values)
    result = np.empty(values.shape, dtype=np.complex128)
    result[inside] = _asin(values[inside])
    result[~inside] = _complex_asin(values[~inside].astype(np.complex128))
    return narrowed(result)


def asin_complex(values):
    """``asin(complex(values))``: the complex C function even inside [-1, 1]."""
    return narrowed(_complex_asin(np.asarray(values).astype(np.complex128)))


def narrowed(values):
    """Store as real an array whose imaginary parts are all exactly zero."""
    return values.real.copy() if np.iscomplexobj(values) and not np.any(values.imag) else values


def angle(values):
    return np.asarray(_atan2(np.imag(values), np.real(values)), dtype=np.float64)


def magnitude(values):
    values = np.asarray(values)
    return np.hypot(values.real, values.imag) if np.iscomplexobj(values) else np.abs(values)


def power(values):
    """``abs(values).^2``."""
    values = magnitude(values)
    return values * values


def product(left, right):
    """Complex product whose four real products are rounded one by one."""
    left, right = np.asarray(left), np.asarray(right)
    if not np.iscomplexobj(left) and not np.iscomplexobj(right):
        return left * right
    result = np.empty(np.broadcast(left, right).shape, dtype=np.complex128)
    if not np.iscomplexobj(left):
        result.real, result.imag = left * right.real, left * right.imag
        return result
    if not np.iscomplexobj(right):
        result.real, result.imag = left.real * right, left.imag * right
        return result
    result.real = left.real * right.real - left.imag * right.imag
    result.imag = left.real * right.imag + left.imag * right.real
    return result


def quotient(left, right):
    """``left./right``; a complex divisor follows Smith's rule, as the GCC runtime does."""
    left, right = np.asarray(left), np.asarray(right)
    if not np.iscomplexobj(left) and not np.iscomplexobj(right):
        return left / right
    a, b, c, d = np.broadcast_arrays(left.real, left.imag, right.real, right.imag)
    result = np.empty(a.shape, dtype=np.complex128)
    with np.errstate(divide="ignore", invalid="ignore"):
        if not np.iscomplexobj(right):
            result.real, result.imag = a / c, b / c
            return result
        swapped = np.abs(c) < np.abs(d)
        ratio = np.where(swapped, c / d, d / c)
        denominator = np.where(swapped, c * ratio + d, d * ratio + c)
        result.real = np.where(swapped, a * ratio + b, b * ratio + a) / denominator
        result.imag = np.where(swapped, b * ratio - a, b - a * ratio) / denominator
    return result


def square_root(values):
    """``sqrt`` of real numbers: all complex as soon as one is negative."""
    if np.any(values < 0):
        return narrowed(np.sqrt(values.astype(np.complex128)))
    return np.sqrt(values)


def phasor(phase):
    """``exp(1i*phase)`` for real phases."""
    result = np.empty(np.shape(phase), dtype=np.complex128)
    result.real, result.imag = cos(phase), sin(phase)
    return result


def total(values):
    """``sum`` accumulated in order; NumPy adds by pairs."""
    return np.cumsum(values)[-1] if np.size(values) else np.float64(0)


def trapz(x, y):
    return 0.5 * total(np.diff(x) * (y[:-1] + y[1:]))


@lru_cache(maxsize=1)
def _fftw():
    core, threaded = find_library("fftw3"), find_library("fftw3_threads")
    if not core or not threaded:
        return None
    try:
        library, threads = ctypes.CDLL(core), ctypes.CDLL(threaded)
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        library.fftw_malloc.argtypes, library.fftw_malloc.restype = [ctypes.c_size_t], pointer
        library.fftw_free.argtypes, library.fftw_free.restype = [pointer], None
        library.fftw_plan_dft_1d.argtypes = [integer, pointer, pointer, integer, ctypes.c_uint]
        library.fftw_plan_dft_r2c_1d.argtypes = [integer, pointer, pointer, ctypes.c_uint]
        library.fftw_plan_dft_1d.restype = library.fftw_plan_dft_r2c_1d.restype = pointer
        library.fftw_execute.argtypes, library.fftw_execute.restype = [pointer], None
        library.fftw_destroy_plan.argtypes, library.fftw_destroy_plan.restype = [pointer], None
        threads.fftw_plan_with_nthreads.argtypes = [integer]
        threads.fftw_init_threads.restype = integer
    except (OSError, AttributeError):
        return None
    return (library, threads) if threads.fftw_init_threads() else None


class Transforms:
    """The plans of one Octave call: one per kind, kept alive together."""

    def __init__(self):
        self._plans = {}
        self._silence = np.errstate(all="ignore")  # Octave divides by zero without a word

    def __enter__(self):
        if _fftw() is None:
            warnings.warn(NO_FFTW, RuntimeWarning, stacklevel=3)
        _LOCK.acquire()
        self._silence.__enter__()
        return self

    def __exit__(self, *_):
        self._silence.__exit__(None, None, None)
        try:
            if self._plans:
                library = _fftw()[0]
                for plan, source, target in self._plans.values():
                    library.fftw_destroy_plan(plan)
                    for buffer in {source, target}:
                        library.fftw_free(buffer)
                self._plans = {}
        finally:
            _LOCK.release()

    def _run(self, kind, values):
        library, threads = _fftw()
        size = values.size
        if (kind, size) not in self._plans:
            source = library.fftw_malloc(16 * size)
            target = source if kind == "real inverse" else library.fftw_malloc(16 * size)
            if not source or not target:
                raise MemoryError("FFTW buffer allocation failed")
            threads.fftw_plan_with_nthreads(FFTW_THREADS)
            if kind == "real":
                plan = library.fftw_plan_dft_r2c_1d(size, source, target, _ESTIMATE)
            else:
                plan = library.fftw_plan_dft_1d(
                    size, source, target, _FORWARD if kind == "complex" else _BACKWARD, _ESTIMATE)
            threads.fftw_plan_with_nthreads(1)  # FFTW's own default, for its other users in this process
            if not plan:
                raise RuntimeError("FFTW plan creation failed")
            self._plans[kind, size] = plan, source, target
        plan, source, target = self._plans[kind, size]

        def view(address, count):
            doubles = ctypes.cast(address, ctypes.POINTER(ctypes.c_double))
            return np.ctypeslib.as_array(doubles, shape=(count,))

        if kind == "real":
            view(source, size)[:] = values
            library.fftw_execute(plan)
            half = view(target, 2 * (size // 2 + 1)).view(np.complex128).copy()
            return np.concatenate((half, np.conj(half[1:(size + 1) // 2])[::-1]))
        view(source, 2 * size).view(np.complex128)[:] = values
        library.fftw_execute(plan)
        return view(target, 2 * size).view(np.complex128).copy()

    def fft(self, values):
        """``fft`` of one column; a real column takes the real transform."""
        values = narrowed(np.asarray(values))
        if _fftw() is None or not values.size:
            return np.fft.fft(values)
        return narrowed(self._run("complex" if np.iscomplexobj(values) else "real", values))

    def ifft(self, values):
        """``ifft`` of one column; both components are divided one by one."""
        values = narrowed(np.asarray(values))
        if _fftw() is None or not values.size:
            return np.fft.ifft(values)
        result = self._run("inverse" if np.iscomplexobj(values) else "real inverse", values)
        result.real /= values.size
        result.imag /= values.size
        return narrowed(result)
