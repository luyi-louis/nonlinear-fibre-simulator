"""Cornell's lower-white ``jet``-derived colour map.

The source reads Octave/MATLAB's current figure when ``m`` is omitted.  A
Python process cannot share that graphical state, so the omitted argument is
the explicitly bounded clean-process profile: 64 rows and no figure.
"""

from __future__ import annotations

import math

import numpy as np


_COLOR_PALETTE = np.array(
    [
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.5, 1.0, 0.5],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_COLOR_DISTANCE = np.cumsum(
    np.array([0.0, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1], dtype=np.float64)
)


def _row_count(m):
    """Reach Python errors at the same logical points as native dimensions."""

    value = np.asarray(m)
    if value.size != 1:
        raise ValueError("Cornell colormap row count is not scalar")
    scalar = value.reshape(-1)[0]
    if np.iscomplexobj(value):
        raise IndexError("Cornell colormap indices must be real integers")
    try:
        numeric = float(scalar)
    except (TypeError, ValueError) as exception:
        raise ValueError("Cornell colormap row count is not numeric") from exception
    if math.isnan(numeric):
        raise ValueError("cannot convert NaN to a Cornell colormap dimension")
    if math.isinf(numeric):
        raise MemoryError("Cornell colormap dimension is too large")
    if numeric != math.trunc(numeric):
        raise ValueError("Cornell colormap row count is not an integer")
    count = int(numeric)
    if count <= 0:
        raise IndexError("Cornell colormap reaches a nonpositive index")
    return count


def whitejet_lower(m=None):
    """Return the untouched Cornell ``whitejet_lower`` RGB table.

    ``m=None`` reproduces a clean Octave process, whose default figure
    colormap has 64 rows.  Explicit scalar row counts preserve the source's
    interpolation, repeated-anchor overwrites, output shape and float64 type.
    """

    count = 64 if m is None else _row_count(m)
    samples = np.floor((count - 1) * _COLOR_DISTANCE + 0.5).astype(np.int64)

    result = np.zeros((count, 3), dtype=np.float64)
    for sample, colour in zip(samples, _COLOR_PALETTE):
        result[sample, :] = colour

    interior_counts = np.diff(samples) - 1
    for interval, interior_count in enumerate(interior_counts):
        if interior_count <= 0:
            continue
        colour_1 = _COLOR_PALETTE[interval]
        colour_2 = _COLOR_PALETTE[interval + 1]
        gradient = np.empty((interior_count, 3), dtype=np.float64)
        for channel in range(3):
            values = np.linspace(
                colour_1[channel],
                colour_2[channel],
                interior_count + 2,
                dtype=np.float64,
            )
            gradient[:, channel] = values[1:-1]
        result[samples[interval] + 1 : samples[interval + 1], :] = gradient

    return np.flipud(result)


__all__ = ["whitejet_lower"]
