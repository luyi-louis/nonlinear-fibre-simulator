"""Faithful, source-specific port of admitted ``gnlse-python`` behaviour."""

from .constants import c, hbar, hplanck, pi
from .dispersion import (
    Dispersion,
    DispersionFiberFromInterpolation,
    DispersionFiberFromTaylor,
)
from .envelopes import (
    CWEnvelope,
    Envelope,
    GaussianEnvelope,
    LorentzianEnvelope,
    SechEnvelope,
)
from .model import GNLSE, GNLSESetup, Solution
from .import_export import read_mat, write_mat
from .nonlinearity import Nonlinearity, NonlinearityFromEffectiveArea
from .raman import raman_blowwood, raman_holltrell, raman_linagrawal
from .visualization import (
    plot_delay_for_distance_slice,
    plot_delay_for_distance_slice_logarithmic,
    plot_delay_vs_distance,
    plot_delay_vs_distance_logarithmic,
    plot_frequency_for_distance_slice,
    plot_frequency_for_distance_slice_logarithmic,
    plot_frequency_vs_distance,
    plot_frequency_vs_distance_logarithmic,
    plot_wavelength_for_distance_slice,
    plot_wavelength_for_distance_slice_logarithmic,
    plot_wavelength_vs_distance,
    plot_wavelength_vs_distance_logarithmic,
    quick_plot,
)

__all__ = [
    "CWEnvelope",
    "Dispersion",
    "DispersionFiberFromInterpolation",
    "DispersionFiberFromTaylor",
    "Envelope",
    "GaussianEnvelope",
    "GNLSE",
    "GNLSESetup",
    "LorentzianEnvelope",
    "Nonlinearity",
    "NonlinearityFromEffectiveArea",
    "SechEnvelope",
    "Solution",
    "c",
    "hbar",
    "hplanck",
    "pi",
    "raman_blowwood",
    "raman_holltrell",
    "raman_linagrawal",
    "read_mat",
    "write_mat",
    "plot_delay_vs_distance",
    "plot_delay_vs_distance_logarithmic",
    "plot_delay_for_distance_slice",
    "plot_delay_for_distance_slice_logarithmic",
    "plot_frequency_vs_distance",
    "plot_frequency_vs_distance_logarithmic",
    "plot_frequency_for_distance_slice",
    "plot_frequency_for_distance_slice_logarithmic",
    "plot_wavelength_vs_distance",
    "plot_wavelength_vs_distance_logarithmic",
    "plot_wavelength_for_distance_slice",
    "plot_wavelength_for_distance_slice_logarithmic",
    "quick_plot",
]
