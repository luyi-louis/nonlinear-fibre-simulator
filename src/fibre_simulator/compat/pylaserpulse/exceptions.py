"""Required GPL-3.0-or-later exception from the pinned ``pyLaserPulse`` source."""


class PropagationMethodNotConvergingError(Exception):
    """Raised when an iterative propagation method does not converge"""


class BoundaryConditionError(Exception):
    """
    Raised when the boundary conditions in active_fibre_base are inadequately
    defined
    """


class NanFieldError(Exception):
    """Raised when the pulse field has NaN values"""


class GridDefinitionIncorrectError(Exception):
    """Raised when the grid definition is inappropriate"""


class PulseDecimationError(Exception):
    """Raised when pulse.interpolate_onto_another_grid is used for decimation"""


class GridCentresDonNotMatch(Exception):
    """
    Raised when pulse.interpolate_onto_another_grid is used, but the
    grid central wavelengths don't match
    """


class GridCentreNotInMaclaurinSeriesDomain(Exception):
    """
    Raised when utils.Maclaurin_coefficients is called and the series limits
    are specified differently to the sim_idx indices, but do not contain the
    grid midpoint index.
    """


__all__ = [
    "PropagationMethodNotConvergingError",
    "BoundaryConditionError",
    "NanFieldError",
    "GridCentreNotInMaclaurinSeriesDomain",
    "GridDefinitionIncorrectError",
    "PulseDecimationError",
    "GridCentresDonNotMatch",
]
