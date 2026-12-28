"""Literal ports of Cornell MMTools' default settings and structure merge.

GPL-v3 lineage.  ``catstruct`` ports version 4.1 of the function written by
Jos van der Geest, as shipped and extended by Cornell with nested merging.
Contract: docs/contracts/cornell-propagation-defaults.md.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat


# MATLAB keeps one warning switch per identifier for the whole session, and
# load_default_GMMNLSE_propagate turns this one off without restoring it.
_WARNING_ENABLED = {"catstruct:DuplicatesFound": True}


class _SettingsError(ValueError):
    def __init__(self, identifier, message):
        super().__init__(message)
        self.identifier = identifier


def _is_struct(value):
    if isinstance(value, (list, tuple)) and any(
        isinstance(item, Mapping) for item in value
    ):
        raise NotImplementedError(
            "MATLAB structure arrays are outside the ported profile"
        )
    return isinstance(value, Mapping)


def _is_empty(value):
    if isinstance(value, (Mapping, str)):
        return False
    return value is None or np.asarray(value).size == 0


def _given(structure, name):
    """MATLAB ``isfield``: false for anything that is not a structure."""

    return isinstance(structure, Mapping) and name in structure


def _scalar(value):
    return np.asarray(value).item()


def catstruct(*varargin):
    """Merge structures; the last value wins, nested structures are merged."""

    if not varargin:
        raise _SettingsError("", "narginchk: not enough input arguments")
    count = len(varargin)
    is_sorted = False
    overwrite = False
    while not _is_struct(varargin[count - 1]):
        option = varargin[count - 1]
        option = option if isinstance(option, str) else None
        if option == "sorted":
            if is_sorted:
                raise _SettingsError(
                    "catstruct:InvalidArgument",
                    '"sorted" is repeated in the arguments.',
                )
            is_sorted = True
        elif option == "overwrite":
            if overwrite:
                raise _SettingsError(
                    "catstruct:InvalidArgument",
                    '"overwrite" is repeated in the arguments.',
                )
            overwrite = True
        else:
            raise _SettingsError(
                "catstruct:InvalidArgument",
                "Last argument should be a structure, or the string "
                '"sorted", "overwrite".',
            )
        count -= 1
        if count < 1:
            raise _SettingsError("", "narginchk: not enough input arguments")

    structures = varargin[:count]
    for position, structure in enumerate(structures, start=1):
        if not _is_struct(structure):
            raise _SettingsError(
                "catstruct:InvalidArgument",
                f"Argument #{position} is not a structure.",
            )

    if count == 1:
        merged = dict(structures[0])
        if is_sorted:
            merged = {name: merged[name] for name in sorted(merged)}
        return copy.deepcopy(merged)

    merged = {}
    occurrences = {}
    for structure in structures:
        for name, value in structure.items():
            merged[name] = value
            occurrences[name] = occurrences.get(name, 0) + 1
    duplicated = [name for name, number in occurrences.items() if number > 1]
    if duplicated:
        if _WARNING_ENABLED["catstruct:DuplicatesFound"]:
            warnings.warn(
                "Fieldnames are not unique between structures.", stacklevel=2
            )
        is_sorted = True
    if is_sorted:
        merged = {name: merged[name] for name in sorted(merged)}
    merged = copy.deepcopy(merged)

    if not overwrite:
        for name in duplicated:
            # The native buffer keeps [] in its unused places, and the search
            # stops at the first value which is not a structure.
            nested = [None] * occurrences[name]
            filled = 0
            for position, structure in enumerate(structures, start=1):
                if name in structure:
                    if not _is_struct(structure[name]):
                        break
                    nested[filled] = structure[name]
                    filled += 1
            if position != 1:
                options = ("sorted",) if is_sorted else ()
                merged[name] = catstruct(*nested, *options)
    return merged


def _load_error():
    return _SettingsError(
        "load_default_GMMNLSE_propagate:LoadError",
        "Please check if the folder name is correct.\n"
        'Use "fiber.MM_folder, fiber.betas_filename, or '
        'fiber.S_tensors_filename" to specify the target folder or filename.',
    )


def _load_named(input_fiber, filename_field):
    """Read one user-named file; every failure becomes the native LoadError."""

    try:
        path = input_fiber["MM_folder"] + input_fiber[filename_field]
        return loadmat(path)
    except Exception as error:
        raise _load_error() from error


def _single_mode_defaults(default_fiber, input_fiber, lambda0):
    if 1e-6 < lambda0 < 1.3e-6:
        betas = (8.8268e6, 4.8821e3, 0.0209, 32.9e-6, -26.7e-9)
        mode_field_diameter = 5.95
    elif lambda0 < 1e-6:
        betas = (9.8810e6, 4.8872e3, 0.0315, 2.0457e-5, 1.2737e-9)
        mode_field_diameter = 4.0
    else:
        betas = (5.8339e6, 4.8775e3, -0.0123, 0.1049e-6, -378.3e-9)
        mode_field_diameter = 8.09
    default_fiber["betas"] = np.asarray(betas).reshape(-1, 1)
    default_fiber["MFD"] = mode_field_diameter
    if _given(input_fiber, "MFD"):
        default_fiber["MFD"] = input_fiber["MFD"]

    Aeff = np.pi * (default_fiber["MFD"] / 2) ** 2 * 1e-12
    default_fiber["SR"] = 1 / Aeff
    if _given(input_fiber, "SR"):
        Aeff = 1 / input_fiber["SR"]
        default_fiber["MFD"] = np.sqrt(Aeff / np.pi) * 2
    return Aeff


def _multimode_defaults(default_fiber, default_sim, input_fiber, input_sim):
    just_load_files = not _given(input_sim, "midx") or _is_empty(
        input_sim["midx"]
    )
    default_sim["midx"] = (
        np.empty((0, 0)) if just_load_files else input_sim["midx"]
    )

    if not _given(input_fiber, "betas") or _is_empty(input_fiber["betas"]):
        stored = _load_named(input_fiber, "betas_filename")
        betas = stored["betas"]
        if betas.shape[0] > 8:
            unit_conversion = 1
            default_fiber["beta_f"] = stored["f"]
        else:
            orders = np.arange(-1, betas.shape[0] - 1, dtype=float)
            unit_conversion = (0.001**orders).reshape(-1, 1)
        if just_load_files:
            default_sim["midx"] = np.arange(
                1, betas.shape[1] + 1, dtype=float
            ).reshape(1, -1)
        chosen = np.asarray(default_sim["midx"]).reshape(-1).astype(int) - 1
        default_fiber["betas"] = betas[:, chosen] * unit_conversion

    if not _given(input_fiber, "SR") or _is_empty(input_fiber["SR"]):
        overlap = _load_named(input_fiber, "S_tensors_filename")["SR"]
        overlap = overlap.reshape(overlap.shape + (1,) * (4 - overlap.ndim))
        if not just_load_files:
            chosen = np.asarray(default_sim["midx"]).reshape(-1).astype(int) - 1
            overlap = overlap[np.ix_(chosen, chosen, chosen, chosen)]
        default_fiber["SR"] = overlap
    else:
        default_fiber["SR"] = input_fiber["SR"]
    overlap = np.asarray(default_fiber["SR"])
    Aeff = 1 / overlap.reshape(overlap.shape + (1,) * (4 - overlap.ndim))[
        0, 0, 0, 0
    ]
    default_fiber["MFD"] = np.sqrt(Aeff / np.pi) * 2
    return Aeff


def _ordered_sum(values):
    return np.cumsum(values)[-1] if values.size else 0.0


def _overlap_factor(folder, modes, lambda0, doped_diameter):
    """Integrate each stored mode over Cornell's circular doped region."""

    wavelength = math.floor(lambda0 * 1e10 + 0.5)

    def stored(mode):
        return loadmat(f"{folder}mode{int(mode)}wavelength{wavelength}.mat")

    x = stored(modes[0])["x"].reshape(-1)
    profiles = np.zeros((x.size, x.size, len(modes)))
    for index, mode in enumerate(modes):
        content = stored(mode)
        x = content["x"].reshape(-1)
        profiles[:, :, index] = content["phi"]
    # Sums run in native order, column after column, so that round-off follows
    # Octave instead of NumPy's memory-dependent pairwise blocks.
    column_totals = np.cumsum(np.abs(profiles) ** 2, axis=0)[-1:]
    profiles = profiles / np.sqrt(np.cumsum(column_totals, axis=1)[:, -1:])
    xx, yy = np.meshgrid(x, x)
    doped_region = np.sqrt(xx**2 + yy**2) < doped_diameter / 2
    return np.asarray(
        [_ordered_sum(profiles[:, :, index].T[doped_region.T] ** 2)
         for index in range(len(modes))]
    ).reshape(1, -1)


def load_default_GMMNLSE_propagate(
    input_fiber=None, input_sim=None, type_of_mode="single_mode"
):
    """Complete user settings with Cornell's correlated default values."""

    _WARNING_ENABLED["catstruct:DuplicatesFound"] = False
    if type_of_mode not in ("single_mode", "multimode"):
        raise _SettingsError(
            "LoadDefaultGMMNLSEPropagate:TypeOfModeError",
            'It should be either "single_mode" or "multimode".',
        )

    c = 2.99792458e-4
    default_fiber = {}
    default_sim = {}
    if _given(input_sim, "f0"):
        default_sim["lambda0"] = c / _scalar(input_sim["f0"])
    elif _given(input_sim, "lambda0"):
        default_sim["lambda0"] = _scalar(input_sim["lambda0"])
    else:
        default_sim["lambda0"] = 1030e-9
    lambda0 = default_sim["lambda0"]

    default_fiber["material"] = "silica"
    default_fiber["n2"] = 2.3e-20
    if type_of_mode == "single_mode":
        default_sim["midx"] = 1.0
        Aeff = _single_mode_defaults(default_fiber, input_fiber, lambda0)
    else:
        Aeff = _multimode_defaults(
            default_fiber, default_sim, input_fiber, input_sim
        )
    if _given(input_fiber, "gain_doped_diameter"):
        diameter = input_fiber["gain_doped_diameter"]
        default_fiber["gain_doped_diameter"] = diameter
        default_fiber["gain_Aeff"] = np.pi * (diameter * 1e-6 / 2) ** 2
    else:
        default_fiber["gain_doped_diameter"] = default_fiber["MFD"]
        default_fiber["gain_Aeff"] = Aeff

    if _given(input_sim, "gain_model") and _scalar(input_sim["gain_model"]) == 1:
        default_fiber["dB_gain"] = (
            input_fiber["dB_gain"] if _given(input_fiber, "dB_gain") else 30.0
        )
        default_fiber["gain_coeff"] = (
            default_fiber["dB_gain"] * math.log(10) / 10
        )
        default_fiber["gain_fwhm"] = 40e-9
        if type_of_mode == "multimode":
            modes = np.asarray(default_sim["midx"]).reshape(-1)
            default_fiber["gain_coeff"] = default_fiber[
                "gain_coeff"
            ] * _overlap_factor(
                input_fiber["MM_folder"], modes, lambda0,
                _scalar(default_fiber["gain_doped_diameter"]),
            )
        for name, value in (
            ("gain_tau", 840e-6),
            ("t_rep", 1 / 15e6),
            ("gain_cross_section", 6.43e-25 + 4.53e-26),
        ):
            usable = _given(input_fiber, name) and not _is_empty(
                input_fiber[name]
            )
            default_fiber[name] = input_fiber[name] if usable else value
        h = 6.626e-34
        default_fiber["saturation_intensity"] = (
            h * (c * 1e12) / lambda0
            / default_fiber["gain_cross_section"]
            / default_fiber["gain_tau"]
            * default_fiber["t_rep"]
        )
        default_fiber["saturation_energy"] = (
            default_fiber["saturation_intensity"]
            * default_fiber["gain_Aeff"]
            * 1e9
        )
    else:
        for name in (
            "dB_gain", "gain_cross_section", "gain_tau", "t_rep", "gain_coeff",
            "gain_fwhm", "saturation_energy", "saturation_intensity",
        ):
            default_fiber[name] = np.empty((0, 0))

    default_sim.update(
        f0=c / lambda0,
        dz=1000e-6,
        save_period=0.0,
        ellipticity=0.0,
        MPA={"M": 10.0, "n_tot_max": 20.0, "n_tot_min": 2.0, "tol": 1e-6},
        scalar=True,
        adaptive_dz={
            "threshold": 1e-6 if type_of_mode == "single_mode" else 1e-3
        },
        gpu_yes=True,
        include_Raman=True,
        gain_model=0.0,
        rmc={
            "model": False,
            "varn": 0.0,
            "stdQ_polarizedmode": 0.0,
            "lambda0": lambda0,
            "downsampling_factor": 1.0,
        },
        cs={"cs": 1.0, "model": 1.0},
        pulse_centering=True,
        gpuDevice={"Index": 1.0},
        progress_bar=True,
        progress_bar_name="",
        cuda_dir_path=str(Path(__file__).resolve().parent / "cuda"),
    )

    results = []
    for defaults, given, name, identifier in (
        (default_fiber, input_fiber, "input_fiber", "InputFiberError"),
        (default_sim, input_sim, "input_sim", "InputSimError"),
    ):
        if _is_empty(given):
            results.append(copy.deepcopy(defaults))
        elif _is_struct(given):
            results.append(catstruct(defaults, given))
        else:
            raise _SettingsError(
                f"LoadDefaultGMMNLSEPropagate:{identifier}",
                f'"{name}" should be a "structure".',
            )
    return tuple(results)


__all__ = ["catstruct", "load_default_GMMNLSE_propagate"]
