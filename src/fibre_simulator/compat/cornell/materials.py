"""Literal material-coefficient table from Cornell MMTools."""

from __future__ import annotations

import numpy as np


def Sellmeier_coefficients(material):
    """Return Cornell's ordered coefficient rows for one exact material key."""

    try:
        key = np.asarray(material).item()
    except ValueError:
        key = material
    if key == "silica":
        a = np.array([0.6961663, 0.4079426, 0.8974794])
        b = np.array([0.0684043, 0.1162414, 9.896161])
    elif key == "As2S3":
        a = np.array([1.898367, 1.922297, 0.87651, 0.11887, 0.95699])
        b = np.array([0.15, 0.25, 0.35, 0.45, 27.3861])
    elif key == "H2":
        a = np.array([0.0148956 / 180.7, 0.0049037 / 92])
        b = np.sqrt(np.array([1 / 180.7, 1 / 92]))
    elif key == "Xe":
        a = np.array([103701.61e-8, 31228.61e-8])
        b = np.sqrt(np.array([12.75e-3, 0.561e-3]))
    elif key == "air":
        a = np.array([0.05792105 / 238.0185, 0.00167917 / 57.362])
        b = np.sqrt(np.array([1 / 238.0185, 1 / 57.362]))
    elif key in ("N2", "N2O"):
        a = np.array([6.8552e-5, 3.243157e-2 / 144])
        b = np.sqrt(np.array([0, 1 / 144]))
    elif key == "O2":
        a = np.array([1.181494e-4, 9.708931e-3 / 75.4]) * 293.15 / 273.15
        b = np.sqrt(np.array([0, 1 / 75.4]))
    elif key == "Ar":
        a = np.array([6.786711e-5, 3.0182943e-2 / 144])
        b = np.sqrt(np.array([0, 1 / 144]))
    elif key == "Kr":
        a = np.array([26102.88e-8, 56946.82e-8])
        b = np.sqrt(np.array([2.01e-6, 10.043e-3]))
    elif key == "Ne":
        a = np.array([9154.48e-8, 4018.63e-8])
        b = np.sqrt(np.array([656.97e-6, 5.728e-3]))
    elif key == "He":
        a = np.array([4977.77e-8, 1856.94e-8])
        b = np.sqrt(np.array([28.54e-6, 7.760e-3]))
    elif key == "CH4":
        a = np.array(
            [
                871.9e-6,
                2 * 16.50e-8 / (3019.6e-4) ** 2,
                2 * 7.5e-8 / (1304e-4) ** 2,
            ]
        )
        b = np.array([0, 1 / 3019.6e-4, 1 / 1304e-4])
    elif key == "CO2":
        a = np.array(
            [
                6.99100e-2 / 166.175,
                1.44720e-3 / 79.609,
                6.42941e-5 / 56.3064,
                5.21306e-5 / 46.0196,
                1.46847e-6 / 0.0584738,
            ]
        )
        b = np.sqrt(
            np.array(
                [
                    1 / 166.175,
                    1 / 79.609,
                    1 / 56.3064,
                    1 / 46.0196,
                    1 / 0.0584738,
                ]
            )
        )
    elif key in ("sapphire", "Al2O3-o"):
        a = np.array([1.4313493, 0.65054713, 5.3414021])
        b = np.array([0.0726631, 0.1193242, 18.028251])
    elif key == "BK7":
        a = np.array([1.03961212, 0.231792344, 1.01046945])
        b = np.sqrt(np.array([0.00600069867, 0.0200179144, 103.560653]))
    elif key == "N-SF1":
        a = np.array([1.60865158, 0.237725916, 1.51530653])
        b = np.sqrt(np.array([0.0119654879, 0.0590589722, 135.521676]))
    elif key == "N-SF10":
        a = np.array([1.62153902, 0.256287842, 1.64447552])
        b = np.sqrt(np.array([0.0122241457, 0.0595736775, 147.468793]))
    elif key == "N-SF11":
        a = np.array([1.73759695, 0.313747346, 1.89878101])
        b = np.sqrt(np.array([0.013188707, 0.0623068142, 155.23629]))
    elif key == "N-SF14":
        a = np.array([1.69022361, 0.288870052, 1.7045187])
        b = np.sqrt(np.array([0.0130512113, 0.061369188, 149.517689]))
    elif key == "CaF2":
        a = np.array([0.5675888, 0.4710914, 3.8484723])
        b = np.array([0.050263605, 0.1003909, 34.649040])
    elif key == "N-LAK21":
        a = np.array([1.22718116, 0.420783743, 1.01284843])
        b = np.sqrt(np.array([0.00602075682, 0.0196862889, 88.4370099]))
    elif key == "Al2O3-e":
        a = np.array([1.5039759, 0.55069141, 6.5927379])
        b = np.array([0.0740288, 0.1216529, 20.072248])
    else:
        raise ValueError("Material isn't in this repository yet.")
    return a.reshape(1, -1), b.reshape(1, -1)


__all__ = ["Sellmeier_coefficients"]
