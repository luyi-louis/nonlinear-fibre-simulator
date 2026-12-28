"""Faithful, source-specific ports of admitted ``pyofss`` behaviour."""

from . import field
from .amplifier import Amplifier
from .bit import Bit, Bit_stream, generate_bitstream, generate_prbs
from .domain import (
    Domain,
    DomainError,
    NotIntegerError,
    OutOfRangeError,
    dlambda_to_dnu,
    dnu_to_dlambda,
    lambda_to_nu,
    lambda_to_omega,
    nu_to_lambda,
    nu_to_omega,
    omega_to_lambda,
    omega_to_nu,
)
from .field import (
    chirp,
    fft,
    fftshift,
    ifft,
    ifftshift,
    phase,
    spectral_power,
    temporal_power,
)
from .cw import Cw
from .filter import Filter
from .fibre import Fibre
from .gaussian import Gaussian, GaussianError
from .generator import Generator, convert_pulse_width
from .linearity import Linearity
from .linearity_conversions import (
    convert_alpha_to_dB,
    convert_alpha_to_linear,
    convert_dispersion_to_engineering,
    convert_dispersion_to_physical,
)
from .metrics import Metrics, calculate_regenerator_factor, generate_eye_data
from .nonlinearity_helpers import calculate_gamma, calculate_raman_term
from .nonlinearity import Nonlinearity
from .sech import Sech, SechError
from .solver import NoDerivativeFunctionError, Solver, SolverError
from .storage import Storage, reduce_to_range
from .stepper import Stepper
from .system import System

__all__ = [
    "Amplifier",
    "Bit",
    "Bit_stream",
    "Cw",
    "Domain",
    "DomainError",
    "Filter",
    "Fibre",
    "Gaussian",
    "GaussianError",
    "Generator",
    "Linearity",
    "Metrics",
    "NotIntegerError",
    "Nonlinearity",
    "NoDerivativeFunctionError",
    "OutOfRangeError",
    "Sech",
    "SechError",
    "Solver",
    "SolverError",
    "Storage",
    "Stepper",
    "System",
    "chirp",
    "calculate_gamma",
    "calculate_raman_term",
    "calculate_regenerator_factor",
    "convert_alpha_to_dB",
    "convert_alpha_to_linear",
    "convert_dispersion_to_engineering",
    "convert_dispersion_to_physical",
    "convert_pulse_width",
    "dlambda_to_dnu",
    "dnu_to_dlambda",
    "fft",
    "fftshift",
    "generate_bitstream",
    "generate_eye_data",
    "generate_prbs",
    "field",
    "ifft",
    "ifftshift",
    "lambda_to_nu",
    "lambda_to_omega",
    "nu_to_lambda",
    "nu_to_omega",
    "omega_to_lambda",
    "omega_to_nu",
    "phase",
    "reduce_to_range",
    "spectral_power",
    "temporal_power",
]

