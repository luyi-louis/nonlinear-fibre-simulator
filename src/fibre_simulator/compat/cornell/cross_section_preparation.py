"""Literal ports of the scripts that built Cornell's cross-section tables.

GPL-v3 lineage.  Contract: docs/contracts/cornell-cross-section-preparation.md.
The digitised curves are never copied here: every function takes a dictionary,
original file name to matrix of numbers.
"""

from __future__ import annotations

import numpy as np

from ._octave_elementwise import real_exponential, real_power
from .fibre_building import _linspace


def _curves(files, *names):
    """Private copies of the matrices a script reads, as finite real doubles."""

    result = []
    for name in names:
        values = np.array(files[name], ndmin=2)
        if np.iscomplexobj(values):
            raise NotImplementedError(f"{name}: only real numbers are ported")
        result.append(values.astype(np.float64))
    return result


def _finite(*columns):
    if not all(np.all(np.isfinite(column)) for column in columns):
        raise NotImplementedError("only finite numbers are ported")


def _linear(points, values, wanted):
    """``interp1(points, values, wanted, "linear", 0)``, operation by operation."""

    count = points.size
    if count < 2:
        raise ValueError("interp1: minimum of 2 points required in each dimension")
    _finite(points)
    steps = np.diff(points)
    if not (np.all(steps >= 0) or np.all(steps <= 0)):
        order = np.argsort(points, kind="stable")
        points, values = points[order], values[order]
        steps = np.diff(points)
    if np.any(steps == 0):
        raise NotImplementedError("repeated abscissae are not ported")
    sense = 1.0 if points[-1] > points[0] else -1.0
    place = np.searchsorted(sense * points, sense * wanted, side="right") - 1
    place = np.clip(place, 0, count - 2)
    with np.errstate(all="ignore"):
        slope = np.diff(values) / steps
        result = slope[place] * (wanted - points[place]) + values[place]
    low, high = min(points[0], points[-1]), max(points[0], points[-1])
    result[(wanted < low) | (wanted > high)] = 0
    return result


def _smooth(values, span=5):
    """MATLAB's ``smooth(values, span)``: a moving average, narrower at both ends."""

    count = values.size
    if count == 0:
        raise NotImplementedError("an empty curve cannot be smoothed")
    _finite(values)
    span = min(span, count)
    half = (span - 1 + span % 2 - 1) // 2
    index = np.arange(count)
    reach = np.minimum(np.minimum(index, index[::-1]), half)
    result = np.zeros(count)
    for step in range(-half, half + 1):  # one term after another
        kept = np.flatnonzero(abs(step) <= reach)
        result[kept] += values[kept + step]
    return result / (2 * reach + 1)


def _powers(base, exponents):
    """``base.^exponents`` for two real columns, by the C library."""

    if np.any(base < 0):
        raise NotImplementedError("a negative section would become complex")
    return np.array(
        [real_power(one, two) for one, two in zip(base, exponents)], dtype=np.float64
    ).reshape(base.shape)


def _area(x, y):
    """``trapz(x, y)``."""

    terms = np.diff(x) * (y[1:] + y[:-1])
    return 0.5 * (np.add.accumulate(terms)[-1] if terms.size else 0.0)


def _stacked(x, sections, scale=None):
    """Join the columns as the script writes them, negative sections set to zero."""

    y = np.stack(sections, axis=1)
    if scale is not None:
        y = y * scale
    y[y < 0] = 0
    return np.column_stack((x * 1e-9, y))


def _between(curve, low, high):
    """Rows of a curve strictly between two wavelengths, as two columns."""

    kept = curve[(curve[:, 0] > low) & (curve[:, 0] < high)]
    return kept[:, 0], kept[:, 1]


def prepare_erbium_table(files):
    """Port of ``Er/tmp.m``: wavelength in m, then fifteen sections in m^2."""

    data1, data3, data2, a12, e21, a23, e32 = _curves(
        files, "Er (optiwave and Smirnov).xlsx", "absorption_ErZSG.csv", "esa980.csv",
        "2700a.csv", "2700e.csv", "4400a.csv", "4400e.csv",
    )
    _finite(data1[:, :4], data3[:, :2], data2[:, :2], a12[:, :2], e21[:, :2],
            a23[:, :2], e32[:, :2])
    wavelength = data1[:, 0] * 1e9
    short, long = wavelength < 950, wavelength > 1200
    a15 = wavelength[short], data1[short, 3]
    a01 = wavelength[long], data1[long, 1]
    e10 = wavelength[long], data1[long, 2]

    data3[:, 1] = data3[:, 1] * 4.802e-25 / 1.35496
    a02 = _between(data3, 900, 1100)
    a03 = _between(data3, 750, 900)
    a04 = _between(data3, 600, 750)
    peak = (data3[:, 0] > 520.2) & (data3[:, 0] < 523.6)
    data3[peak, 1] = _smooth(data3[peak, 1])
    a05 = _between(data3, 505, 600)
    a06 = _between(data3, 470, 505)
    a07 = _between(data3, 427.2, 470)
    a08 = _between(data3, -np.inf, 427.2)
    if a02[0].size == 0:
        raise NotImplementedError("no absorption between 900 and 1100 nm")

    a26 = data2[:, 0], data2[:, 1] * 1e-24 * np.max(a02[1]) / 1.70532e-25
    a12, e21, a23, e32 = (
        (curve[:, 0], curve[:, 1] * 1e-24) for curve in (a12, e21, a23, e32)
    )
    used = (a15, a03, a02, a01, e10, a26, a12, e21, a23, e32)
    points = np.concatenate([curve[0] for curve in used])
    x = _linspace(
        min(350.0, min(np.min(data3[:, 0]), np.min(points))), np.max(points), 1000
    )
    return _stacked(x, [
        _linear(*curve, x) for curve in
        (a08, a07, a06, a05, a04, a03, a02, a01, a15, a26, a12, a23, e10, e21, e32)
    ])


def prepare_holmium_table(files):
    """Port of ``Ho/tmp.m``: wavelength in m, then six sections in m^2."""

    a01, e10, data3, data4 = _curves(files, "a.csv", "e.csv", "GSA.csv", "ESA.csv")
    _finite(a01[:, :2], e10[:, :2], data3[:, :2], data4[:, :2])
    w = data3[:, 0]
    ground = data3[:, 1] / 0.679205 * 0.291508
    a04, a03, a02 = ground.copy(), ground.copy(), ground.copy()
    a04[(w < 0.5815) | (w > 0.746)] = 0
    a03[(w < 0.746) | (w > 1)] = 0
    a02[(w < 1) | (w > 1.4)] = 0
    excited = data4[:, 1] / 0.76894 * 0.0988206

    w = w * 1e3
    points = np.concatenate((w, a01[:, 0], e10[:, 0]))
    x = _linspace(np.min(points), np.max(points), 5000)

    def twice(abscissae, values):
        return _smooth(_smooth(_linear(abscissae, values, x), 20), 20)

    return _stacked(x, [
        twice(w, a04), twice(w, a03), twice(w, a02),
        _smooth(_linear(a01[:, 0], a01[:, 1], x)),
        twice(data4[:, 0], excited), twice(e10[:, 0], e10[:, 1]),
    ], 1e-24)


def prepare_thulium_table(files):
    """Port of ``Tm/tmp.m``: the table and the two areas the script displays.

    The areas are those of the 786 nm band before and after the adjustment that
    the author makes for the sake of the Judd-Ofelt parameters.
    """

    numbered = [f"{index}.csv" for index in range(1, 12)]
    curves = _curves(files, *numbered, "thorlabs_e.csv", "thorlabs_a.csv")
    _finite(*(curve[:, :2] for curve in curves))
    data1, data2, data3, data4, data5, data6, data7, data8, data9, data10, data11 = (
        curve[:, :2] for curve in curves[:11]
    )
    data13, data12 = curves[11][:, :2], curves[12][:, :2]

    data1[data1[:, 0] < 600, 1] = 0
    band = (data1[:, 0] > 730) & (data1[:, 0] < 940)
    wavelength, section = data1[band, 0], data1[band, 1]
    before = _area(wavelength, section)
    with np.errstate(all="ignore"):
        shape = section / np.max(section, initial=-np.inf)
        distance = wavelength - 786.2
        exponent = (100 + 0.1) - 100 * real_exponential(
            -(distance * distance) / 150.0**2)
        data1[band, 1] = section * (1.2 * _powers(shape, exponent))
    after = _area(wavelength, data1[band, 1])

    # Meant for the 1636 nm band, which the Thorlabs curve replaces below: only
    # 1380 to 1400 nm reach the table.
    band = data1[:, 0] > 1380
    wavelength, section = data1[band, 0], data1[band, 1]
    if section.size:
        with np.errstate(all="ignore"):
            shape = section / np.max(section)
            distance = wavelength - 1635.68
            exponent = -real_exponential(-(distance * distance) / 80.0**2)
            data1[band, 1] = section * _powers(shape, exponent)

    data5 = np.concatenate((data5, [[463.5, 0.0]]))
    data5[data5[:, 0] < 428.3, 1] = 0
    data1 = np.concatenate((data5, data1))

    edges = (-np.inf, 520, 740, 875, 1400)
    ground = [data1[(data1[:, 0] > low) & (data1[:, 0] <= high)]
              for low, high in zip(edges[:-1], edges[1:])]
    if np.count_nonzero(data1[:, 0] > 1400) < 2:
        raise ValueError("interp1: minimum of 2 points required in each dimension")

    scale = np.max(data4[:, 1]) / np.max(data13[:, 1])
    data13[:, 1] = _smooth(data13[:, 1] * scale, 10)
    data12[:, 1] = _smooth(_smooth(data12[:, 1], 60), 60) * scale
    for side, first, last in (
        (data12[:, 0] < 1500, -4, 0), (data12[:, 0] > 1961, 0, -4),
    ):
        count = np.count_nonzero(side)
        if count:
            ramp = _linspace(first, last, count) if count > 1 else np.array([last])
            data12[side, 1] = data12[side, 1] * real_exponential(ramp.astype(float))

    limits = (data1, data2, data3, data4, data5, data6, data7, data8, data9, data10,
              data11)
    x = _linspace(min(curve[0, 0] for curve in limits),
                  max(curve[-1, 0] for curve in limits), 3000)

    def section_of(curve, unit):
        return _linear(curve[:, 0], curve[:, 1], x) * unit

    table = _stacked(x, [
        *(section_of(curve, 1e-25) for curve in ground), section_of(data12, 1e-25),
        section_of(data2, 1e-25), section_of(data3, 1e-26), section_of(data8, 1e-25),
        section_of(data10, 1e-24), section_of(data6, 1e-25), section_of(data9, 1.0),
        section_of(data7, 1e-25), section_of(data13, 1e-25), section_of(data11, 1e-24),
    ])
    return table, (before, after)


def prepare_neodymium_table(files):
    """Port of ``Nd/plotter.m``: wavelength in m, then thirteen sections in m^2."""

    data, data2, data3 = _curves(
        files, "Nd (Martin thesis 2006).xlsx", "1.csv", "2.csv")
    _finite(data[:, :3], data2[:, :2], data3[:, :2])
    wavelength = data[:, 0]

    def kept(values, low, high):
        values = values.copy()
        values[(wavelength < low) | (wavelength > high)] = 0
        return values

    edges = (-np.inf, 445.5e-9, 492.4e-9, 555.4e-9, 643e-9, 723.5e-9, 778.4e-9,
             848.6e-9, 1000e-9)
    sections = [kept(data[:, 1], low, high) for low, high in zip(edges[:-1], edges[1:])]

    x = wavelength * 1e9
    infrared = _linear(data2[:, 0], data2[:, 1], x) / 1225.69 * 0.793125e-24
    sections.append(_smooth(kept(infrared, 1652.15e-9, 1696.6e-9), 20))
    excited = kept(
        _linear(data3[:, 0], data3[:, 1], x) * 0.669461e-24, 1265e-9, 1401e-9)
    for _ in range(50):
        excited = kept(_smooth(excited, 10), 1280e-9, 1410e-9)
    sections.append(excited)

    sections += [kept(data[:, 2], low, high) for low, high in (
        (-np.inf, 1000e-9), (1000e-9, 1200e-9), (1200e-9, np.inf))]
    return np.column_stack((wavelength, *sections))


def table_text(table):
    """The text the scripts write: fifteen characters, nine digits, comma, newline."""

    rows = np.asarray(table, dtype=float)
    line = ",".join(["%15.9g"] * rows.shape[1]) + "\n"
    text = "".join([line % tuple(row) for row in rows.tolist()])
    return text.replace("nan", "NaN").replace("inf", "Inf")


__all__ = [
    "prepare_erbium_table",
    "prepare_holmium_table",
    "prepare_neodymium_table",
    "prepare_thulium_table",
    "table_text",
]
