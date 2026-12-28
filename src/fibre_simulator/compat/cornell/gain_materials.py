"""Literal gain-material parameters faithful to Cornell MMTools."""

from __future__ import annotations

import math


_MULTIPHONON_PARAMETERS = {
    "tellurite": (6.3e10, 4.7e-3, 700.0),
    "phosphate": (5.4e12, 4.7e-3, 1200.0),
    "borate": (2.9e12, 3.8e-3, 1400.0),
    "silicate": (5.4e12, 4.7e-3, 1200.0),
    "germanate": (3.4e10, 4.9e-3, 900.0),
    "als": (1e10, 2.9e-3, 350.0),
    "gls": (1e10, 2.9e-3, 350.0),
    "zbla": (1.88e10, 5.77e-3, 460.0),
    "silica": (1.4e12, 3.8e-3, 1100.0),
    "zblan": (1.89e5, 2.08e-3, 550.0),
    "yag": (1.204e8, 3.53e-3, 600.0),
}


def multiphonon_decay_parameters(material):
    """Return Cornell's ``(Bel, alpha, hw)`` for an exact material label."""

    try:
        coefficient, alpha, phonon_energy = _MULTIPHONON_PARAMETERS[
            material.lower()
        ]
    except (AttributeError, KeyError) as exception:
        raise ValueError(f"unknown Cornell material: {material!r}") from exception
    effective_coefficient = coefficient * math.exp(
        -2 * alpha * phonon_energy
    )
    return effective_coefficient, alpha, phonon_energy


__all__ = ["multiphonon_decay_parameters"]
