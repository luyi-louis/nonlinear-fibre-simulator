"""Faithful numerical subset of the locally pinned ``pygrin`` source."""

from importlib import import_module

from .model import (
    ABCD,
    BFL,
    EFL,
    FFL,
    NA,
    cardinal_points,
    full_meridional_curve,
    gradient,
    hyperbolic_secant_profile_index,
    image_distance,
    image_mag,
    max_angle,
    meridional_curve,
    parabolic_profile_index,
    period,
)

__all__ = (
    "ABCD",
    "BFL",
    "EFL",
    "FFL",
    "NA",
    "cardinal_points",
    "full_meridional_curve",
    "gradient",
    "hyperbolic_secant_profile_index",
    "image_distance",
    "image_mag",
    "max_angle",
    "meridional_curve",
    "parabolic_profile_index",
    "period",
    "plot_principal_planes",
)


def __getattr__(name):
    if name == "plot_principal_planes":
        return getattr(import_module(f"{__name__}.plotting"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
