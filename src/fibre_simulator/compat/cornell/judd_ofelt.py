"""Literal port of Cornell MMTools' radiative and multiphonon decay rates.

GPL-v3 lineage.  Contract: docs/contracts/cornell-population-gain.md.
The level and Sellmeier tables are read from ``material_folder``; the
intensity parameters below are the literature constants written in the source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ._octave_elementwise import real_exponential, real_power
from .cross_sections import read_cross_sections_Tm
from .gain_materials import multiphonon_decay_parameters

# File; rows (one-based, as in the source) of the ground state and upward; how
# many of the lowest levels its table of pairs covers (holmium omits one).
_LEVELS = {
    "Er": ("JO_erbium.mat", (15, 14, 13, 12, 11, 10, 8, 7, 5), 15),
    "Nd": ("JO_neodymium.mat", (21, 20, 19, 18, 17, 16, 14, 12, 11, 6, 3, 2), 21),
    "Tm": ("JO_thulium.mat", (13, 12, 11, 10, 9, 7, 6, 5), 13),
    "Ho": ("JO_holmium.mat", (15, 14, 13, 12, 11), 14),
}
_TM_BANDS, _TM_DEGENERACY = (7, 9, 10, 11, 12), 13
# Materials whose measured intensity parameters replace the fit.
_LISTED = {
    "Er": ("silica", "silicate", "fluorophosphate", "chalcohalide", "zblan",
           "fluoride", "germanate", "tellurite"),
    "Nd": ("silica", "silicate"),
}
_LISTED["Tm"] = _LISTED["Ho"] = _LISTED["Er"]
_OMEGA = {
    "Er": {"silica": (8.36, 1.76, 0.82), "silicate": (4.26, 0.81, 0.46),
           "fluorophosphate": (2.75, 1.69, 1.15),
           "zblan": (2.51, 1.41, 0.956), "fluoride": (2.51, 1.41, 0.956),
           "tellurite": (5.54, 1.70, 1.22)},
    "Nd": {"silicate": (3.30, 4.68, 5.18), "silica": (5.02, 3.81, 2.56)},
    "Tm": {"silica": (6.23, 1.91, 1.36), "silicate": (3.08, 0.99, 0.40),
           "fluorophosphate": (3.01, 2.56, 1.54),
           "chalcohalide": (5.80, 1.60, 1.30), "zblan": (1.96, 1.36, 1.16),
           "fluoride": (1.96, 1.36, 1.16), "germanate": (6.11, 1.41, 1.31),
           "tellurite": (4.73, 0.84, 1.15)},
    "Ho": {"silica": (1.97, 1.47, 1.23), "silicate": (3.14, 3.04, 0.94),
           "fluorophosphate": (2.05, 3.77, 1.28),
           "chalcohalide": (0.10, 4.97, 0.98), "zblan": (1.86, 1.90, 1.32),
           "fluoride": (1.86, 1.90, 1.32), "germanate": (7.83, 6.37, 2.05),
           "tellurite": (4.33, 2.49, 0.97)},
}


def _labels(cells):
    return [str(np.asarray(cell).reshape(-1)[0]) for cell in np.ravel(cells)]


def _transition_table(levels, covered):
    """Row of each level pair in the table that lists every pair once.

    Equal to the four index matrices written out in the source.
    """

    index = np.asarray(levels) - levels[0] + covered
    low = np.minimum(index[:, None], index[None, :])
    high = np.maximum(index[:, None], index[None, :])
    position = (low - 1) * covered - low * (low - 1) // 2 + (high - low)
    # Diagonal entries are never used; the source points them at row one.
    return np.where(low == high, 1, position) - 1


def _refractive_index(coefficients, wavelength):
    squared = wavelength**2
    value = (
        coefficients[0]
        + coefficients[1] * squared / (squared - coefficients[2])
        + coefficients[3] * squared / (squared - coefficients[4])
    )
    return np.sqrt(np.asarray(value, dtype=complex))


def _fit_tm(data, coefficients, cross_section_file):
    wavelength = np.linspace(426, 2500, 1000).reshape(-1, 1) * 1e-9
    absorption = np.hstack(read_cross_sections_Tm(cross_section_file, wavelength)[:5])
    line = wavelength[:, 0]
    steps = np.diff(line)[:, None]

    def trapezium(values):
        return np.sum(steps * (values[1:] + values[:-1]), axis=0) / 2

    total = trapezium(absorption)
    centre = trapezium(line[:, None] * absorption) / total
    index = _refractive_index(coefficients, centre * 1e6).real
    chi = ((index**2 + 2) / 3) ** 2
    strength = (
        total * 10.413487e33 * index / chi * _TM_DEGENERACY / (centre * 1e9)
    )
    matrix = np.asarray(data["raree"], dtype=float)[np.asarray(_TM_BANDS) - 1]
    return np.linalg.solve(matrix.T @ matrix, matrix.T @ strength)


@np.errstate(all="ignore")
def calc_Judd_Ofelt(gain_rate_eqn, *, material_folder, cross_section_folder=None):
    """Return ``Arad`` (1/s), ``Gamma`` (1/s) and the level names, low to high."""

    medium = gain_rate_eqn["gain_medium"]
    base = gain_rate_eqn["base_medium"]
    folder = Path(material_folder)
    filename, levels, covered = _LEVELS[medium]
    data = loadmat(folder / filename)
    rows = np.asarray(levels) - 1
    # The files store integers compactly; MATLAB loads them as doubles.
    energy = np.asarray(data["energy"], dtype=float).reshape(-1)
    degeneracy = np.asarray(data["num"], dtype=float).reshape(-1)[rows]
    listed = base.lower() in _LISTED[medium]
    if not listed and medium != "Tm":
        raise UnboundLocalError(
            f"GSA is undefined: no intensity fit for {medium} in {base!r}"
        )

    materials = loadmat(folder / "JO_Sellmeier_base_material.mat")
    wanted = "sio2" if base.lower() == "silica" else base.lower()
    names = [name.lower() for name in _labels(materials["material"])]
    if wanted not in names:
        raise IndexError(f"no Sellmeier coefficients for base medium {base!r}")
    coefficients = np.asarray(materials["sellmeier"], dtype=float)[names.index(wanted)]
    if listed:
        omega = _OMEGA[medium][base.lower()]
    else:
        omega = _fit_tm(
            data, coefficients,
            Path(cross_section_folder) / gain_rate_eqn["cross_section_filename"],
        )

    selected = energy[rows]
    wavelength = 1e4 / np.abs(selected[None, :] - selected[:, None])
    index = _refractive_index(coefficients, wavelength)
    index = np.where(np.abs(index.imag) > 0, 1.45, index).real
    chi = ((index**2 + 2) / 3) ** 2
    position = _transition_table(levels, covered)
    strengths = [
        np.asarray(data[f"s{k}"], dtype=float).reshape(-1)[position]
        for k in (1, 2, 3, 4)
    ]
    electric = sum(strengths[k] * omega[k] for k in range(3))
    # Every pair takes the degeneracy of its higher level.
    order = np.arange(len(levels))
    upper = degeneracy[np.maximum(order[:, None], order[None, :])]
    dipole = (
        7.235432e10 * index * chi * (electric * 1e-20)
        / (upper * real_power(wavelength * 1e-4, 3))
    )
    magnetic = (
        2.697348e10 * real_power(index, 3) / (upper * real_power(wavelength * 1e3, 3))
        * strengths[3]
    )
    coefficient, alpha, phonon = multiphonon_decay_parameters(base)
    gaps = np.diff(selected)
    gamma = coefficient * real_exponential(-alpha * (gaps - 2 * phonon))
    return (
        dipole + magnetic, gamma.reshape(-1, 1),
        [_labels(data["layere"])[row] for row in rows],
    )


__all__ = ["calc_Judd_Ofelt"]
