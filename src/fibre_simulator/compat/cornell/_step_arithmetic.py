"""Transforms, products and sums of the propagation steps, rounded as GNU Octave rounds them.

Contract: docs/contracts/cornell-step-arithmetic.md.  An adaptive step compares
two nearly equal estimates: the last bits of the field decide the next length.
NumPy ends on other last bits than Octave in five places: its FFT is not FFTW,
its complex product fuses a multiplication with an addition, ``abs`` and ``log``
have vector loops of their own, and ``sum`` adds by pairs.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import math

import numpy as np

from . import _octave_rounding as rounding
from ._octave_rounding import narrowed, power, product

_PLANS = OrderedDict()  # (kind, points, columns) -> plan and its two buffers
_KEPT = 12


def _library():
    """The FFTW library shared with ``_octave_rounding``, with whole-array plans."""

    tools = rounding._fftw()
    if tools is None:
        return None
    library = tools[0]
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    layout = [pointer, pointer, integer, integer]
    many = [integer, pointer, integer, *layout, *layout]
    library.fftw_plan_many_dft.restype = pointer
    library.fftw_plan_many_dft.argtypes = [*many, integer, ctypes.c_uint]
    library.fftw_plan_many_dft_r2c.restype = pointer
    library.fftw_plan_many_dft_r2c.argtypes = [*many, ctypes.c_uint]
    return tools


def _release(library, plan, buffers):
    library.fftw_destroy_plan(plan)
    for buffer in buffers:
        library.fftw_free(buffer)


def _view(address, count):
    doubles = ctypes.cast(address, ctypes.POINTER(ctypes.c_double))
    return np.ctypeslib.as_array(doubles, shape=(count,))


def _plan(kind, points, columns):
    """One plan for all columns, as Octave asks FFTW; the oldest one goes first."""

    key = kind, points, columns
    if key in _PLANS:
        _PLANS.move_to_end(key)
        return _PLANS[key]
    library, threads = _library()
    size = 16 * points * columns
    source = library.fftw_malloc(size)
    target = source if kind == "real inverse" else library.fftw_malloc(size)
    if not source or not target:
        raise MemoryError("FFTW buffer allocation failed")
    threads.fftw_plan_with_nthreads(rounding.FFTW_THREADS)
    layout = (
        1, ctypes.byref(ctypes.c_int(points)), columns,
        source, None, 1, points, target, None, 1, points,
    )
    if kind == "real":
        plan = library.fftw_plan_many_dft_r2c(*layout, rounding._ESTIMATE)
    else:
        sense = rounding._FORWARD if kind == "complex" else rounding._BACKWARD
        plan = library.fftw_plan_many_dft(*layout, sense, rounding._ESTIMATE)
    if not plan:
        raise RuntimeError("FFTW plan creation failed")
    _PLANS[key] = plan, source, target
    if len(_PLANS) > _KEPT:
        old, *buffers = _PLANS.popitem(last=False)[1]
        _release(library, old, set(buffers))
    return _PLANS[key]


def _transform(values, inverse):
    """Transform every column of an array of any number of axes."""

    values = narrowed(np.asarray(values))
    if rounding._fftw() is None or not values.size:
        return (np.fft.ifft if inverse else np.fft.fft)(values, axis=0)
    points = values.shape[0]
    columns = values.size // points
    if np.iscomplexobj(values):
        kind = "inverse" if inverse else "complex"
    else:
        kind = "real inverse" if inverse else "real"
    with rounding._LOCK:
        plan, source, target = _plan(kind, points, columns)
        flat = values.reshape(-1, order="F")
        if kind == "real":
            _view(source, values.size)[:] = flat
        else:
            _view(source, 2 * values.size).view(np.complex128)[:] = flat
        rounding._fftw()[0].fftw_execute(plan)
        raw = _view(target, 2 * values.size)
        # Octave divides the two parts, one by one.
        result = (raw / points if inverse else raw.copy()).view(np.complex128)
    if kind == "real":
        result = result.reshape((points, columns), order="F")
        half = points // 2 + 1
        result[half:] = np.conj(result[1:points - half + 1][::-1])
    return result.reshape(values.shape, order="F")


def fft(values):
    """``fft(values, [], 1)``."""

    return _transform(values, False)


def ifft(values):
    """``ifft(values, [], 1)``."""

    return _transform(values, True)


def total(values, axis):
    """``sum(values, axis)`` without the axis: one term after another."""

    values = np.asarray(values)
    if values.shape[axis] == 0:
        return np.sum(values, axis=axis)
    return np.take(np.add.accumulate(values, axis=axis), -1, axis=axis) + 0.0


_log = np.frompyfunc(math.log, 1, 1)


def log(values):
    """``log`` of real numbers; the C library's where the result is finite."""

    values = np.asarray(values)
    if np.iscomplexobj(values):
        return np.log(values)
    with np.errstate(all="ignore"):
        result = np.array(np.log(values), dtype=np.float64, ndmin=1)
    usable = np.reshape((values > 0) & np.isfinite(values), result.shape)
    if np.any(usable):
        result[usable] = _log(np.reshape(values, result.shape)[usable])
    return result.reshape(values.shape)


__all__ = ["fft", "ifft", "log", "narrowed", "power", "product", "total"]
