"""Literal port of Cornell MMTools' gain-medium preparation (CPU).

GPL-v3 lineage.  Contract: docs/contracts/cornell-population-gain.md.
The caller names the two table folders; no table value lives in this module.
"""

from __future__ import annotations

from functools import partial, wraps
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat

from .cross_sections import (
    read_cross_sections_2levels,
    read_cross_sections_Er,
    read_cross_sections_Ho,
    read_cross_sections_Nd,
    read_cross_sections_Tm,
)
from .erbium_population import FJ_Er
from .gain_population import population_nonlinear_terms
from .ho_population import FJ_Ho
from .judd_ofelt import calc_Judd_Ofelt
from .neodymium_population import FJ_Nd
from ._late_arithmetic import power, total
from ._octave_elementwise import real_power
from ._octave_rounding import product
from .thulium_population import FJ_Tm

_EQUATIONS = {"Er": FJ_Er, "Nd": FJ_Nd, "Tm": FJ_Tm, "Ho": FJ_Ho}
# Reader; section names in file order; one-based population each multiplies.
# A name starting with "emi" emits (+1), every other one absorbs (-1).
_SECTIONS = {
    "Yb": (read_cross_sections_2levels, ("GSA01", "emi10"), (1, 2)),
    "Er": (
        read_cross_sections_Er,
        ("GSA08", "GSA07", "GSA06", "GSA05", "GSA04", "GSA03", "GSA02", "GSA01",
         "ESA15", "ESA26", "ESA12", "ESA23", "emi10", "emi21", "emi32"),
        (1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 3, 2, 3, 4),
    ),
    "Nd": (
        read_cross_sections_Nd,
        ("GSA011", "GSA010", "GSA09", "GSA08", "GSA07", "GSA06", "GSA05",
         "GSA04", "GSA03", "ESA49", "emi40", "emi41", "emi42"),
        (1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5),
    ),
    "Tm": (
        read_cross_sections_Tm,
        ("GSA05", "GSA04", "GSA03", "GSA02", "GSA01", "ESA14", "ESA35", "ESA13",
         "ESA23", "emi50", "emi30", "emi31", "emi10", "emi32"),
        (1, 1, 1, 1, 1, 2, 4, 2, 3, 6, 4, 4, 2, 4),
    ),
    "Ho": (
        read_cross_sections_Ho,
        ("GSA04", "GSA03", "GSA02", "GSA01", "ESA14", "emi10"),
        (1, 1, 1, 1, 2, 2),
    ),
}
_EMPTY = np.zeros((0, 0))


class _GainInfoError(ValueError):
    def __init__(self, identifier, message):
        super().__init__(message)
        self.identifier = identifier


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _number(value):
    """A NumPy scalar: unlike Python's, it divides by zero as MATLAB does."""

    return np.float64(np.asarray(value).item())


def _silent(function):
    """MATLAB divides by zero and overflows without a word.

    One ``errstate`` per call: used as a decorator, NumPy 1.26 shares the saved
    state between nested calls and leaves the caller's warnings switched off.
    """

    @wraps(function)
    def wrapped(*arguments, **named):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return function(*arguments, **named)

    return wrapped


def _copy(gain_rate_eqn):
    """The source works by value: copy the struct and its nested equations."""

    result = dict(gain_rate_eqn)
    if "N" in result:
        result["N"] = {**result["N"], "eqn": dict(result["N"].get("eqn", {}))}
    return result


def _load_medium_parameters(
    gain_rate_eqn, *, cross_section_folder, material_folder
):
    result = _copy(gain_rate_eqn)
    medium = result["gain_medium"]
    if medium == "Yb":
        # Only the word "Nufern" counts in the name the user asked for.
        nufern = "Nufern" in str(result.get("cross_section_filename", ""))
        result["cross_section_filename"] = (
            "Yb_Gen_VIII_Cross_Section (Nufern).txt" if nufern
            else "Liekki Yb_AV_20160530.txt"
        )
        result.setdefault("N", {"eqn": {}})["eqn"]["tau"] = 840e-6
        result["base_medium"] = "silica"
        result["energy_levels"] = ["2F7/2", "2F5/2"]
    elif medium in _EQUATIONS:
        result["cross_section_filename"] = f"{medium}.txt"
        if medium == "Nd":
            result.setdefault("base_medium", "silica")
        if material_folder is None:
            raise ValueError(f"material_folder is required for {medium}")
        rates = calc_Judd_Ofelt(
            result, material_folder=material_folder,
            cross_section_folder=cross_section_folder,
        )
        equations = result.setdefault("N", {"eqn": {}})["eqn"]
        equations["Arad"], equations["Gammai"], result["energy_levels"] = rates
        equations["ss"] = _EQUATIONS[medium]()
    return result


@_silent
def _load_N_related_parameters(gain_rate_eqn, N_total):
    result = _copy(gain_rate_eqn)
    silica_density, silica_mass, avogadro = 2.2e-12, 60.0835, 6.02214076e23
    silica = silica_density / silica_mass * avogadro
    # MATLAB's max skips NaN: an infinite density is NaN outside the core.
    ratio = silica / np.fmax.reduce(np.asarray(N_total, dtype=float), axis=None)
    medium = result["gain_medium"]
    if medium == "Yb":
        terms = _EMPTY.copy()
    elif medium == "Tm":
        tm_mass, calibration = 168.93421, 1.523
        weight = tm_mass / (tm_mass + silica_mass * ratio) * 100 * calibration
        terms = population_nonlinear_terms(medium, weight)
    elif medium in _EQUATIONS:
        terms = population_nonlinear_terms(medium, _EMPTY)
    else:
        return result
    result.setdefault("N", {"eqn": {}})["eqn"]["kijkl"] = terms
    return result


def _load_cross_sections(gain_rate_eqn, lam, *, cross_section_folder):
    result = _copy(gain_rate_eqn)
    medium = result["gain_medium"]
    if medium not in _SECTIONS:
        raise UnboundLocalError(f"no cross sections for gain medium {medium!r}")
    reader, names, populations = _SECTIONS[medium]
    necessary = np.concatenate((
        [_number(result["absorption_wavelength_to_get_N_total"]) * 1e-9],
        [_number(result["pump_wavelength"]) * 1e-9],
        np.asarray(lam, dtype=float).reshape(-1) * 1e-9,
    ))
    values = [
        section[:, 0] * 1e12  # um^2
        for section in reader(
            Path(cross_section_folder) / result["cross_section_filename"], necessary
        )
    ]
    pump = {name: value[1].item() for name, value in zip(names, values)}
    sections = {
        name: value[2:].reshape(1, 1, 1, 1, -1) for name, value in zip(names, values)
    }
    signs = [1.0 if name.startswith("emi") else -1.0 for name in names]
    result["plusminus"] = np.asarray(signs).reshape(1, 1, 1, 1, 1, 1, 1, -1)
    result["N_idx"] = np.asarray(populations, dtype=float).reshape(1, -1)
    # Ground-state sections, summed from the lowest upper level to the highest.
    ground = sum(
        value[0] for name, value in reversed(list(zip(names, values)))
        if name.startswith("GSA")
    )
    return result, sections, pump, float(ground)


def gain_medium(*, cross_section_folder, material_folder=None):
    """Return the source's three loaders, bound to the caller's folders."""

    return {
        "load_medium_parameters": partial(
            _load_medium_parameters, cross_section_folder=cross_section_folder,
            material_folder=material_folder,
        ),
        "load_N_related_parameters": _load_N_related_parameters,
        "load_cross_sections": partial(
            _load_cross_sections, cross_section_folder=cross_section_folder
        ),
    }


def _stack(sections):
    """Gather one struct of sections along the native eighth axis."""

    columns = [np.asarray(value, dtype=float).reshape(-1) for value in
               sections.values()]
    return np.stack(columns, axis=1).reshape(1, 1, 1, 1, -1, 1, 1, len(columns))


def _int16(value):
    """MATLAB int16(): nearest, ties away from zero, saturating."""

    rounded = np.copysign(np.floor(np.abs(value) + 0.5), value)
    return int(np.clip(rounded, -32768, 32767))


def _load_profiles(fiber, modes, wavelength, gain):
    """Read, normalise, crop to the core and downsample the mode profiles."""

    label = _int16(_int16(wavelength) * 10)
    profiles, x = [], None
    for mode in modes:
        path = f"{fiber['MM_folder']}mode{int(mode)}wavelength{label}.mat"
        data = loadmat(path)
        profiles.append(np.asarray(data["phi"]))
        x = np.asarray(data["x"], dtype=float).reshape(-1) if x is None else x
    profiles = np.stack(profiles, axis=2)
    dx = abs(x[1] - x[0])
    norms = np.sqrt(total(total(power(profiles), 0), 1)) * dx
    profiles = profiles / norms

    radius = _number(gain["core_diameter"]) / 2
    factor = int(_number(gain["downsampling_factor"]))
    first = np.flatnonzero(x > -radius)[0] - 1
    last = np.flatnonzero(x < radius)[-1] + 1
    if first < 0 or last >= x.size:
        raise IndexError("the mode profiles do not extend beyond the core")
    chosen = slice(first, last + 1, factor)
    x = x[chosen]
    profiles = profiles[chosen, chosen]
    column, row = np.meshgrid(x, x)
    core = (column**2 + row**2) <= radius**2
    return profiles * core[:, :, None], dx, dx * factor, core


def _trapezium(values, dx):
    """trapz(trapz(x,1),2)*dx^2, over the two transverse axes."""

    for _ in range(2):
        values = 0.5 * total(values[1:] + values[:-1], 0)[0]
    return values * dx**2


def _available_memory():
    """Last column of ``free -b``, as the source reads it on Linux."""

    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    raise NotImplementedError("give memory_limit: only Linux is read here")


@_silent
def gain_info(
    fiber, sim, gain_rate_eqn, lam, mode_profiles=None, *,
    cross_section_folder, material_folder=None,
):
    """Prepare ``gain_rate_eqn`` for the rate-equation gain.

    ``lam`` is in nm.  ``mode_profiles`` is ignored, exactly as in the source.
    """

    if _true(sim["gpu_yes"]):
        raise NotImplementedError("CUDA execution is outside this port")
    modes = np.asarray(sim["midx"], dtype=float).reshape(-1)
    single = modes.size == 1 and not _true(sim["rmc"]["model"])
    gain = _copy(gain_rate_eqn)
    gain["include_ASE"] = not _true(gain["ignore_ASE"])
    folder = fiber.get("MM_folder", "")
    gain["load_profiles"] = "MM_folder" in fiber and np.size(folder) > 0 and (
        not isinstance(folder, str) or folder != ""
    )
    if _true(gain["linear_oscillator"]):
        gain["reuse_data"] = True

    lam = np.asarray(lam, dtype=float).reshape(-1)
    if np.any(lam < 0):
        raise _GainInfoError(
            "gain_info:lambdaError",
            'Wavelength, the "lambda" input variable, cannot be negative.\n'
            "If possible, don't use the pulse frequency as the center of the "
            "frequency window, which helps offset the frequency window from "
            "getting close to zero.\nUse find_tw_f0() to help do this.",
        )
    steps = np.diff(lam)
    if np.all(steps >= 0) or np.all(steps <= 0):
        lam = np.fft.ifftshift(lam)
    full = lam
    scale = int(_number(sim["cs"]["cs"]))
    if scale > 1:
        lam = lam[::scale]

    loaders = gain_medium(
        cross_section_folder=cross_section_folder, material_folder=material_folder
    )
    gain = loaders["load_medium_parameters"](gain)
    gain, sections, pump_sections, ground = loaders["load_cross_sections"](gain, lam)
    if scale > 1:
        full_sections = loaders["load_cross_sections"](gain, full)[1]

    core_radius = _number(gain["core_diameter"]) / 2
    core_area = np.pi * core_radius**2
    if gain["load_profiles"]:
        profiles, _, dx, core = _load_profiles(fiber, modes, lam[0], gain)
        gain["mode_profile_dx"] = dx
    pump_overlap = 1 / (np.pi * (_number(gain["cladding_diameter"]) / 2) ** 2)
    if not single:
        if not gain["load_profiles"]:
            raise UnboundLocalError(
                "core_region is undefined: multimode gain needs fiber['MM_folder']"
            )
        pump_overlap = pump_overlap * core
    if not gain["load_profiles"]:
        V = 2 * np.pi * core_radius / (lam[0] * 1e-3) * _number(gain["core_NA"])
        if V < 0.8 or V > 2.8:
            warnings.warn(
                "For the computation of the fundamental mode, I use \"Whitley's "
                'Gaussian-mode approximation". It works only in the range of '
                f"V=0.8-2.8.\nCurrent V number is {V:4.2f}",
                RuntimeWarning, stacklevel=3,  # past the decorator
            )
        width = 0.616 + 1.66 * V ** (-3 / 2) + 0.987 * V ** (-6)
        signal_overlap = (1 - np.exp(-2 / width**2)) / core_area
    else:
        signal_overlap = product(
            profiles[:, :, :, None], np.conj(profiles)[:, :, None, :]
        )
        if single:
            whole = total(signal_overlap.reshape(-1, order="F"), 0)[0]
            signal_overlap = whole.real * dx**2 / core_area

    ratio = _number(gain["core_diameter"]) / _number(gain["cladding_diameter"])
    absorption = _number(gain["absorption_to_get_N_total"])
    with np.errstate(all="ignore"):
        grown = real_power(10.0, absorption / 10).item()
    # The C library's logarithm, where it exists.
    grown = math.log(grown) if 0 < grown < np.inf else np.log(grown)
    N_total = grown / (ratio**2 * ground * 1e6)
    if gain["load_profiles"] and not single:
        N_total = N_total * core
    gain = loaders["load_N_related_parameters"](gain, N_total)

    if gain["include_ASE"]:
        if np.size(gain["sponASE_spatial_modes"]) == 0:
            gain["sponASE_spatial_modes"] = modes.size
        elif _number(gain["sponASE_spatial_modes"]) < modes.size:
            raise _GainInfoError(
                "gain_info:NumASEError",
                "The number of ASE spatial modes need to be larger than that of "
                "the signal field.",
            )
    signal_integral, pump_integral = _EMPTY.copy(), _EMPTY.copy()
    if len(gain["energy_levels"]) == 2 and gain["load_profiles"] and not single:
        signal_integral = _trapezium(
            signal_overlap * N_total[:, :, None, None], dx
        )[None, None]
        pump_integral = _trapezium(pump_overlap * N_total, dx)
    if "memory_limit" not in gain:
        gain["memory_limit"] = _available_memory() / 2
    gain.setdefault("saved_data", _EMPTY.copy())

    gain["cross_sections_pump"] = _stack(pump_sections)
    gain["cross_sections"] = _stack(sections)
    gain["overlap_factor"] = {"pump": pump_overlap, "signal": signal_overlap}
    gain["N_total"] = N_total
    gain["FmFnN"] = signal_integral
    gain["GammaN"] = pump_integral
    if scale > 1:
        gain["cross_sections0"] = _stack(full_sections)
    return gain


__all__ = ["gain_info", "gain_medium"]
