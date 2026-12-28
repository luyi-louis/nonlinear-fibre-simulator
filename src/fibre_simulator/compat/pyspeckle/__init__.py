"""Faithful, source-isolated ports from ``pyspeckle`` 0.6.1."""

from .analysis import autocorrelation, local_contrast
from .copula import box_muller, tvalues, zvalues
from .dynamics import create_boiling_speckle
from .generators import (
    create_exponential,
    create_from_aperture,
    create_unpolarized,
)
from .noise import create_correlated, create_phase_screen
from .oct import create_oct_speckle
from .plots import local_contrast_plot, slice_plot, statistics_plot

__all__ = (
    "local_contrast",
    "autocorrelation",
    "box_muller",
    "zvalues",
    "tvalues",
    "create_exponential",
    "create_from_aperture",
    "create_unpolarized",
    "create_correlated",
    "create_phase_screen",
    "create_boiling_speckle",
    "create_oct_speckle",
    "statistics_plot",
    "local_contrast_plot",
    "slice_plot",
)
