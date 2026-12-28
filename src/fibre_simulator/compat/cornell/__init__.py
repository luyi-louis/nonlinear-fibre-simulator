"""Source-specific ports from the GPL-v3 Cornell MMTools lineage."""

from .algorithm_gain import (
    betas_expansion_including_polarization_modes,
    check_nummodes,
    gaussian_gain,
)
from .algorithm_noise import input_pulse_shot_noise, shot_noise
from .algorithm_primitives import MPA_AM_coeff, create_damped_freq_window
from .beam_metrics import calcMFD
from .colormap import whitejet_lower
from .components import (
    calc_filter_matrix,
    saturable_absorber_action_NPE,
    saturable_absorber_action_simple,
    spatial_filter_moderesolved,
)
from .convergence import check_convergence
from .diagnostics import (
    calc_RMS,
    calc_Stokes_parameters,
    calc_duration_bandwidth,
    calc_ellipticity,
    calc_spectrum,
    get_Aeff,
)
from .dispersion import calc_D_op
from .erbium_population import FJ_Er
from .fibre_profiles import build_GRIN, build_step
from .gain_materials import multiphonon_decay_parameters
from .gain_population import population_nonlinear_terms
from .ho_population import FJ_Ho
from .interpolation_helpers import remove_zeros
from .materials import Sellmeier_coefficients
from .mode_coupling import calc_mode_coupling_matrix
from .narrowband_scaledft import NarrowbandScaledFT, narrowband_scaledFT
from .parabolic_fit import fit_parabola
from .pulse import (
    build_MMgaussian,
    build_MMparabolic,
    build_MMsoliton,
    build_MMspectralGaussian,
    build_noisy_MMgaussian,
)
from .pulse_recovery import pulse_recover_stretching_dechirping
from .random_mode_coupling import calc_effective_rmc_matrix
from .raman import Raman_model
from .rmc_strength import rmc_std_Q
from .scalar_helpers import (
    accumulated_dispersion,
    accumulated_nonlinear_phase,
    add_nonlinear_phase,
)
from .spectral_filters import (
    Lyot_spectral_filter,
    edgepass_spectral_filter,
    gaussian_spectral_filter,
)
from .spatial import decompose_into_modes
from .spatial_helpers import recompose_into_space, spatial_field_resizing
from .srsk import calc_SRSK
from .thulium_population import FJ_Tm
from .time_windows import find_tw_f0, redefine_field_time_window
from .transform_limited import calc_transform_limited

__all__ = [
    "FJ_Er",
    "FJ_Ho",
    "FJ_Tm",
    "Lyot_spectral_filter",
    "MPA_AM_coeff",
    "NarrowbandScaledFT",
    "Raman_model",
    "Sellmeier_coefficients",
    "accumulated_dispersion",
    "accumulated_nonlinear_phase",
    "add_nonlinear_phase",
    "betas_expansion_including_polarization_modes",
    "build_GRIN",
    "build_MMgaussian",
    "build_MMparabolic",
    "build_MMsoliton",
    "build_MMspectralGaussian",
    "build_noisy_MMgaussian",
    "build_step",
    "calcMFD",
    "calc_D_op",
    "calc_RMS",
    "calc_SRSK",
    "calc_Stokes_parameters",
    "calc_duration_bandwidth",
    "calc_effective_rmc_matrix",
    "calc_ellipticity",
    "calc_filter_matrix",
    "calc_mode_coupling_matrix",
    "calc_spectrum",
    "calc_transform_limited",
    "check_convergence",
    "check_nummodes",
    "create_damped_freq_window",
    "decompose_into_modes",
    "edgepass_spectral_filter",
    "find_tw_f0",
    "fit_parabola",
    "gaussian_gain",
    "gaussian_spectral_filter",
    "get_Aeff",
    "input_pulse_shot_noise",
    "multiphonon_decay_parameters",
    "narrowband_scaledFT",
    "population_nonlinear_terms",
    "pulse_recover_stretching_dechirping",
    "recompose_into_space",
    "redefine_field_time_window",
    "remove_zeros",
    "rmc_std_Q",
    "saturable_absorber_action_NPE",
    "saturable_absorber_action_simple",
    "shot_noise",
    "spatial_field_resizing",
    "spatial_filter_moderesolved",
    "whitejet_lower",
]
