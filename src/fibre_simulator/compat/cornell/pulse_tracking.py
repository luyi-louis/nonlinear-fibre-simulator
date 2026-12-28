"""Literal port of Cornell MMTools' ``pulse_tracker``.

GPL-v3 lineage.  Contract: docs/contracts/cornell-late-helpers.md.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ._late_arithmetic import LateHelperError, matrix, power, total, trapezium

_LEAST_ROUND_TRIPS = 5
_SETTLED = 0.008


def _sum(values):
    return total(total(values, 0), 1).item()


def _centre(field):
    """Shift the pulse centre to the middle; return the field and the shift."""

    count = field.shape[0]
    intensity = power(field)
    position = np.arange(-(count // 2), (count - 1) // 2 + 1).reshape(-1, 1)
    with np.errstate(all="ignore"):
        centre = np.floor(np.divide(_sum(position * intensity), _sum(intensity)))
    if np.isnan(centre) or centre == 0:  # nan: a field of zeros
        return field, 0
    return np.roll(field, -int(centre), axis=0), int(centre)


def _smoothed(values):
    """``conv(values, ones(10,1), 'same')``, newest sample added first."""

    count = values.size
    full = np.zeros(count + 9)
    for lag in range(10):
        full[lag:lag + count] += values
    return full[5:5 + count]


def _is_multipulsing(field, findpeaks):
    if findpeaks is None:
        raise NotImplementedError(
            "the search for several pulses needs MATLAB's findpeaks, with its "
            "widths and prominences; pass findpeaks=, or stay below convergence"
        )
    profile = _smoothed(np.ravel(total(power(field), 1)))
    limit = np.fmax.reduce(profile) / 1.001
    peaks, places, widths = findpeaks(
        profile.reshape(-1, 1), MinPeakHeight=limit, WidthReference="halfheight",
        MinPeakProminence=limit / 1.1,
    )
    if np.size(peaks) == 0:
        raise NotImplementedError("no peak found: this outcome is not ported")
    highest = int(np.nanargmax(np.ravel(peaks)))
    width = float(np.ravel(widths)[highest])
    place = float(np.ravel(places)[highest])
    left = int(max(1, math.floor(place - width / 2 * 3)))
    right = int(min(profile.size, math.ceil(place + width / 2 * 3)))
    ratio = np.divide(
        trapezium(profile[left - 1:right]), trapezium(profile)
    ).item()
    if not ratio < 0.7:
        return False
    places = findpeaks(
        profile.reshape(-1, 1), MinPeakHeight=limit / 2,
        MinPeakDistance=min(profile.size - 2, 2 * width),
    )[1]
    if np.size(places) <= 1:
        return False
    # More than one pulse carries a share of the energy that counts.
    warnings.warn(
        "Double-pulsing!" if np.size(places) == 2 else "Multi-pulsing!",
        RuntimeWarning, stacklevel=3,
    )
    return True


def pulse_tracker(input_field, dt=None, time_delay=None, energy=None, *,
                  findpeaks=None):
    """Return the centred field, whether several pulses run, and the delay.

    With ``energy`` (one value per round trip, zeros after the last one),
    nothing happens before the sixth round trip.  ``findpeaks(values,
    **options)`` returns heights, one-based places and widths.
    """

    given = [value is not None for value in (dt, time_delay, energy)]
    if given not in ([False] * 3, [True, True, False], [True] * 3):
        raise LateHelperError(
            "pulse_tracker:InputArgumentError",
            "The number of input arguments should be 1, 3, or 4.",
        )
    alone = not given[0]
    is_struct = isinstance(input_field, dict)
    if is_struct:
        field = np.asarray(input_field["fields"])
        field = field.reshape(field.shape[:2] + (-1,), order="F")[:, :, -1]
        dt = input_field["dt"]
    else:
        field = matrix(input_field)
        if field.ndim > 2:
            raise NotImplementedError("only a field of one page is ported")
    delay = 0 if alone else time_delay
    multipulsing, search = False, energy is None
    if energy is not None:
        energy = np.ravel(energy)
        empty = np.flatnonzero(energy == 0)
        trips = int(empty[0]) if empty.size else 0
        if trips > _LEAST_ROUND_TRIPS:
            last = energy[trips - 5:trips]
            with np.errstate(all="ignore"):
                slope = (last[2:] - last[:-2]) / 2 / last[1:-1]
                search = not np.any(np.abs(slope) > _SETTLED)
    if energy is None or trips > _LEAST_ROUND_TRIPS:
        field, shift = _centre(field)
        if not alone and shift:
            delay = delay + shift * dt
    if search:
        multipulsing = _is_multipulsing(field, findpeaks)
    field = np.array(field)
    output = {"dt": dt, "fields": field} if is_struct else field
    return output, multipulsing, delay


__all__ = ["pulse_tracker"]
