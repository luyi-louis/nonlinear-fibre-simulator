"""Literal port of the numbers returned by Cornell MMTools' ``analyze_field``.

GPL-v3 lineage.  Contract: docs/contracts/cornell-field-analysis.md.
The figures and the printed text of the source are not ported.
"""

from __future__ import annotations

import math

import numpy as np

from . import _octave_rounding as rounding
from ._late_arithmetic import LateHelperError, matrix, power, total
from .pulse_compressor_search import pulse_compressor

_LIGHT_SPEED = 299792.458  # nm/ps
_POINTS_IN_WIDTH = 50
# Compressor: how many arguments it needs.
_REQUIRED = {
    "Treacy-r": 2, "Treacy-t": 2, "Treacy-beta2": 2, "prism": 2,
    "grism1": 4, "grism2": 4, "Offner1": 3, "Offner2": 4,
}


class _Plans(rounding.Transforms):
    """FFTW plans held as Octave holds them, from the start of a session.

    Octave keeps one plan per kind and frees it before planning another size.
    The plans still alive change the one FFTW chooses next when the size has a
    large prime factor, hence its last bits.
    """

    _FAMILIES = {"real": 0, "complex": 1, "inverse": 2, "real inverse": 2}

    def _run(self, kind, values):
        for key in list(self._plans):
            if key != (kind, values.size) and (
                self._FAMILIES[key[0]] == self._FAMILIES[kind]
            ):
                library = rounding._fftw()[0]
                plan, source, target = self._plans.pop(key)
                library.fftw_destroy_plan(plan)
                for buffer in {source, target}:
                    library.fftw_free(buffer)
        return super()._run(kind, values)


def _fine_times(t, inserted):
    """``interp1`` of the time axis on ``inserted`` more points per step."""

    count = t.size
    number = (inserted + 1) * (count - 1) + 1
    places = np.empty(number + inserted)
    step = (count - 1) / (number - 1)
    half = np.arange(1, (number + 1) // 2)
    places[0], places[number - 1] = 1, count
    places[half] = 1 + half * step
    places[number - 1 - half] = count - half * step
    if number % 2:
        places[number // 2] = (1 + count) / 2
    places[number:] = count + np.arange(1, inserted + 1) / (inserted + 1)
    lower = np.clip(np.floor(places).astype(int), 1, count - 1)
    return np.diff(t)[lower - 1] * (places - lower) + t[lower - 1]


def _widths(findpeaks, field, positions, divisor, prominent):
    if findpeaks is None:
        raise NotImplementedError(
            "the durations need MATLAB's findpeaks, with its widths at half "
            "height; pass findpeaks="
        )
    intensity = power(field)
    threshold = np.fmax.reduce(intensity) / divisor
    options = {"MinPeakHeight": float(threshold), "WidthReference": "halfheight"}
    if prominent:
        options["MinPeakProminence"] = float(threshold / 2)
    return np.ravel(np.asarray(findpeaks(
        intensity.reshape(-1, 1), positions.reshape(-1, 1), **options)))


def _transform_limited(transforms, field, t, findpeaks):
    """Field with a flat spectral phase, and its duration (fs)."""

    amplitude = rounding.magnitude(transforms.ifft(np.fft.ifftshift(field)))
    limited = np.fft.fftshift(transforms.fft(amplitude))
    positions = t * 1e3
    if not _widths(findpeaks, field, positions, 1.01, True).size:
        raise IndexError("index (1): out of bound; value 1 out of bound 0")
    widths = _widths(findpeaks, limited, positions, 1.0001, False)
    if widths.size != 1:
        raise ValueError(
            f"=: nonconformant arguments (op1 is 1x1, op2 is {widths.size}x1)")
    return limited, widths[0]


def _refined(transforms, t, field, findpeaks):
    """Insert points until the transform-limited pulse has fifty in its width."""

    count, dt = t.size, t[1] - t[0]
    split, inserted = math.ceil(count / 2), 5
    while True:
        fine_t = _fine_times(t, inserted)
        spectrum = transforms.ifft(field)
        fine = transforms.fft(np.concatenate(
            (spectrum[:split], np.zeros(count * inserted), spectrum[split:])))
        limited, width = _transform_limited(transforms, fine, fine_t, findpeaks)
        if not width / (dt * 1e3 / (1 + inserted)) < _POINTS_IN_WIDTH:
            return fine_t, fine, limited, width
        inserted = max(5, math.ceil(dt * 1e3 / (width / _POINTS_IN_WIDTH) - 1))


@np.errstate(all="ignore")
def analyze_field(t, f, field, compressor_type, *arguments, findpeaks=None):
    """Return the Strehl ratio, two durations (fs) and the peak power (W).

    ``arguments`` follow the source: what the compressor needs, then
    ``verbose``, ``global_opt`` and ``ASE``; the first and the last only draw in
    the source and have no effect here.  ``findpeaks(values, positions,
    **options)`` returns widths in the unit of the positions.
    """

    if compressor_type not in _REQUIRED:
        raise LateHelperError("", "The value of compressor_type is wrong.")
    required = _REQUIRED[compressor_type]
    if len(arguments) < required:
        missing = len(arguments) + 1
        raise IndexError(f"index ({missing}): out of bound; value {missing} "
                         f"out of bound {len(arguments)}")
    needed, optional = arguments[:required], arguments[required:]
    if len(optional) > 3:
        raise LateHelperError("analyze_field:TooManyInputs",
                              "It takes only at most 3 optional inputs")
    global_opt = optional[1] if len(optional) > 1 else False
    t, f, field = matrix(t), matrix(f), matrix(field)
    if t.shape[1:] != (1,) or t.shape[0] < 2 or field.shape[0] != t.shape[0]:
        raise NotImplementedError("only columns of times and of fields are ported")
    strongest = np.nanargmax(np.ravel(total(power(field), 0)))
    field, t = field[:, strongest], t[:, 0]
    count = t.size
    # The middle of the frequency grid, not the centre of the spectrum.
    wavelength = _LIGHT_SPEED / f.reshape(-1, order="F")[count // 2]
    angle = None
    if compressor_type != "prism":
        angle, *needed = needed
    settings = [*needed, False, global_opt, False]
    if compressor_type != "prism":
        settings.append(-1)
    with _Plans() as transforms:
        fine_t, fine, limited, limited_width = _refined(
            transforms, t, field, findpeaks)
        compressed = pulse_compressor(
            compressor_type, angle, wavelength, fine_t.reshape(-1, 1),
            fine.reshape(-1, 1), *settings, findpeaks=findpeaks,
        )
    peak_power = np.fmax.reduce(power(np.ravel(compressed[2])))
    Strehl_ratio = peak_power / np.fmax.reduce(power(limited))
    return (float(Strehl_ratio), float(np.ravel(compressed[1])[0]),
            float(limited_width), float(peak_power))


__all__ = ["analyze_field"]
