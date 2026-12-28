"""Pure helpers from GPL-3.0-or-later ``pyofss.modules.nonlinearity``."""

from __future__ import annotations

import numpy as np
from numpy import pi

from .domain import Domain


def calculate_gamma(
    nonlinear_index,
    effective_area,
    centre_omega=2.0 * pi * 193.1,
):
    gamma = (
        1.0e24
        * nonlinear_index
        * centre_omega
        / (effective_area * Domain.vacuum_light_speed)
    )
    return gamma


def calculate_raman_term(domain, tau_1=12.2e-3, tau_2=32.0e-3):
    h_R = (tau_2**2 + tau_1**2) / (tau_1 * tau_2**2)
    h_R *= np.exp(-domain.t / tau_2) * np.sin(domain.t / tau_1)
    return h_R


__all__ = ["calculate_gamma", "calculate_raman_term"]
