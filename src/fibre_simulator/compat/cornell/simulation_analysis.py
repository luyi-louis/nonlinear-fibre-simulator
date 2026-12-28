"""Literal port of Cornell MMTools' ``analyze_sim``: saved fields and drawn data.

GPL-v3 lineage.  Contract: docs/contracts/cornell-late-helpers.md.
The four ``analyze_*`` functions draw nothing: they return the curves and maps
that the source hands to ``plot`` and ``pcolor``, in the order of the drawing.
"""

from __future__ import annotations

import numpy as np

from ._late_arithmetic import column_ifft, matrix, pages, power, total, trapezium
from .diagnostics import calc_ellipticity, calc_RMS


def extract_saved_fields(fields, num_max_save, current_z, z_info):
    """Keep at most ``num_max_save`` fields, almost equally spaced."""

    fields = pages(fields)
    kept = float(np.asarray(num_max_save).item())
    count = fields.shape[2]
    if count > kept:
        steps = np.arange(1, np.floor(kept - 1) + 1)
        with np.errstate(all="ignore"):
            chosen = np.concatenate(([1.0], np.ceil(steps * count / (kept - 1))))
    else:
        chosen = np.arange(1.0, count + 1)
    index = chosen.astype(int) - 1
    z = matrix(z_info)
    if z.size == 1:
        saved_z = np.asarray(current_z) + z.item() * (chosen - 1).reshape(1, -1)
    else:
        if index.size and index.max() >= z.size:
            raise IndexError(
                f"z({index.max() + 1}): out of bound {z.size}"
            )
        picked = z.reshape(-1, order="F")[index]
        column = z.ndim == 2 and z.shape[1] == 1 and z.shape[0] > 1
        saved_z = np.asarray(current_z) + picked.reshape(
            (-1, 1) if column else (1, -1)
        )
    # Every axis after the second is read as one, as MATLAB indexes it.
    flat = fields.reshape(fields.shape[:2] + (-1,), order="F")
    return flat[:, :, index].copy(), saved_z


# ------------------------------- drawn data -------------------------------
class _Drawing:
    def __init__(self):
        self.traces, self.figure, self.axes = [], 0, 0

    def new_figure(self):
        self.figure, self.axes = self.figure + 1, 0

    def new_axes(self):
        self.axes += 1

    def _add(self, kind, x, y, c):
        self.traces.append({
            "figure": self.figure, "axes": self.axes, "kind": kind,
            "x": np.array(x, dtype=float).reshape(-1, order="F"),
            "y": np.array(y, dtype=float).reshape(-1, order="F"), "c": c,
        })

    def line(self, x, columns):
        columns = np.asarray(columns, dtype=float)
        if columns.ndim == 1:
            columns = columns.reshape(-1, 1)
        for column in columns.T:
            self._add("line", x, column, None)

    def surface(self, x, y, values):
        self._add("surface", x, y, np.array(values, dtype=float))

    def splices(self, positions, *series):
        """One vertical stroke per splice, over the range of the curves."""

        joined = np.concatenate([np.ravel(item) for item in series])
        ends = [np.fmin.reduce(joined), np.fmax.reduce(joined)]
        for position in positions:
            self.line([position, position], ends)

    def strokes(self, positions, ordinate):
        for position in positions:
            self.line(np.full(ordinate.size, position), ordinate)


def _positions(splice_z):
    return [] if splice_z is None else list(np.ravel(splice_z).astype(float))


def _modes(midx, count):
    if midx is None:
        return np.arange(count)
    return np.ravel(midx).astype(int) - 1


def _along_z(values):
    """``permute(values, [3 2 1])`` for one value per mode and field."""

    return np.transpose(values, (2, 1, 0))[:, :, 0]


def _without_background(values):
    limit = np.fmax.reduce(values, axis=0, keepdims=True) * 1e-3
    return np.where(values < limit, 0.0, values)


@np.errstate(all="ignore")
def analyze_fields(t, f, fields, saved_z, splice_z=None, midx=None):
    """Return energy, RMS bandwidth and duration curves, and the two maps.

    Several modes give the total energy alone, whatever ``midx`` lists.
    """

    t, f, fields = matrix(t), matrix(f), pages(fields)
    count, num_modes = fields.shape[:2]
    chosen, splices = _modes(midx, num_modes), _positions(splice_z)
    dt = t.flat[1] - t.flat[0]  # ps
    c = 299792.458  # nm/ps
    wavelength = c / f  # nm
    kept = np.ravel(wavelength > 0)
    intensity = power(fields)  # W
    energy = _along_z(trapezium(intensity)) * dt / 1e3  # nJ
    drawing = _Drawing()
    drawing.new_figure()
    drawing.new_axes()
    if chosen.size != 1:
        summed = total(energy, 1)
        drawing.line(saved_z, summed)
        drawing.splices(splices, summed)
        return drawing.traces

    span = count * dt
    # FFTW, not NumPy: the RMS bandwidth is a small difference of large squares.
    spectrum = power(
        np.fft.fftshift(column_ifft(fields), axes=0)
    ) * (span * span / 1e3)  # nJ/THz
    duration = np.real(_along_z(calc_RMS(t, _without_background(intensity))[0]))
    positive = wavelength.reshape(-1, 1)[kept]
    bandwidth = np.real(_along_z(
        calc_RMS(positive, _without_background(spectrum)[kept])[0]
    ))
    factor = c / (positive * positive)

    drawing.line(saved_z, energy[:, chosen])
    drawing.splices(splices, energy[:, chosen])
    drawing.new_axes()
    drawing.line(saved_z, bandwidth[:, chosen])
    drawing.splices(splices, bandwidth[:, chosen])
    drawing.new_axes()
    drawing.line(saved_z, duration[:, chosen])
    drawing.new_figure()
    drawing.new_axes()
    drawing.surface(saved_z, t, intensity[:, chosen[0], :])
    drawing.strokes(splices, np.ravel(t))
    drawing.new_axes()
    drawing.surface(
        saved_z, positive, spectrum[kept][:, chosen[0], :] * factor
    )
    drawing.strokes(splices, np.ravel(positive))
    return drawing.traces


def analyze_ellipticity(fields, saved_z, ellipticity):
    """Return the two polarisation angles (degrees) at the peak of mode one."""

    fields = pages(fields)
    phi, theta = calc_ellipticity(fields, ellipticity)[:2]
    peak = np.nanargmax(power(fields[:, 0, :]), axis=0)
    page = np.arange(peak.size)
    drawing = _Drawing()
    drawing.new_figure()
    for angle in (phi, theta):
        drawing.new_axes()
        drawing.line(saved_z, angle[peak, 0, page])
    return drawing.traces


def analyze_gain(saved_z, splice_z, pump, population=None):
    """Return the pump powers and, if given, the level populations in per cent."""

    splices = _positions(splice_z)
    powers = [np.ravel(pump[key]).astype(float) for key in ("forward", "backward")]
    drawing = _Drawing()
    drawing.new_figure()
    drawing.new_axes()
    drawing.line(saved_z, np.stack(powers, axis=1))
    drawing.splices(splices, *powers)
    if population is not None:
        levels = np.asarray(population, dtype=float)
        levels = levels.reshape(levels.shape + (1,) * (4 - levels.ndim))
        levels = np.concatenate((1 - total(levels, 3), levels), axis=3) * 100
        drawing.new_axes()
        drawing.line(saved_z, levels.reshape(-1, levels.shape[3], order="F"))
        drawing.splices(splices, levels)
    return drawing.traces


def analyze_ASE(f, ASE, saved_z, splice_z=None, midx=None):
    """Return the ASE powers (mW) and, for a single mode, the two maps."""

    f, splices = matrix(f), _positions(splice_z)
    spectra = [pages(ASE[key]) for key in ("forward", "backward")]
    chosen = _modes(midx, spectra[0].shape[1])
    powers = [_along_z(trapezium(item, 0, f)) * 1e3 for item in spectra]
    if chosen.size == 1:
        powers = [item[:, chosen] for item in powers]
    else:
        powers = [total(item, 1) for item in powers]
    drawing = _Drawing()
    drawing.new_figure()
    drawing.new_axes()
    for item in powers:
        drawing.line(saved_z, item)
    drawing.splices(splices, *powers)
    if chosen.size == 1:
        drawing.new_figure()
        for item in spectra:
            drawing.new_axes()
            drawing.surface(saved_z, f, item[:, chosen[0], :])
            drawing.strokes(splices, np.ravel(f))
    return drawing.traces


__all__ = [
    "analyze_ASE",
    "analyze_ellipticity",
    "analyze_fields",
    "analyze_gain",
    "extract_saved_fields",
]
