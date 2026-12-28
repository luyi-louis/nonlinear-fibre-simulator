"""Pure conversions from GPL-3.0-or-later ``pyofss.modules.linearity``.

The Python ``and`` shortcut, arithmetic order and historical engineering units
are deliberately retained.  The stateful ``Linearity`` class is not part of
this compatibility lot.
"""

from __future__ import annotations

import numpy as np
from scipy import exp, log10
from scipy.constants import constants


def convert_dispersion_to_physical(D=0.0, S=0.0, Lambda=1550.0):
    if (D == 0.0) and (S == 0.0):
        return (0.0, 0.0)

    factor = Lambda**2 / (2.0 * np.pi * 1.0e-3 * constants.c)
    square_factor = factor**2

    beta_2 = -factor * D
    beta_3 = square_factor * (S + (2.0 * D / Lambda))

    return (beta_2, beta_3)


def convert_dispersion_to_engineering(beta_2=0.0, beta_3=0.0, Lambda=1550.0):
    if (beta_2 == 0.0) and (beta_3 == 0.0):
        return (0.0, 0.0)

    factor_1 = (2.0 * np.pi * 1.0e-3 * constants.c) / (Lambda**2)
    square_factor_1 = factor_1 * factor_1

    factor_2 = (2.0 * factor_1) / Lambda

    D = -factor_1 * beta_2
    S = square_factor_1 * beta_3 + factor_2 * beta_2

    return (D, S)


def convert_alpha_to_linear(alpha_dB=0.0):
    factor = 10.0 * log10(exp(1.0))
    return alpha_dB / factor


def convert_alpha_to_dB(alpha_linear=0.0):
    factor = 10.0 * log10(exp(1.0))
    return alpha_linear * factor


__all__ = [
    "convert_alpha_to_dB",
    "convert_alpha_to_linear",
    "convert_dispersion_to_engineering",
    "convert_dispersion_to_physical",
]
