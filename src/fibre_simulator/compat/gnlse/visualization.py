"""Delay-slice plotting from MIT-licensed ``gnlse-python``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp2d

from .constants import c


def plot_frequency_vs_distance_logarithmic(
    solver,
    ax=None,
    norm=None,
    frequency_range=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    lIW = np.fliplr(
        10
        * np.log10(
            np.abs(solver.AW) ** 2 / norm,
            where=(np.abs(solver.AW) ** 2 > 0),
        )
    )
    frequency = (solver.W - solver.w_0) / 2 / np.pi

    if frequency_range is not None:
        iis = np.logical_and(
            frequency >= frequency_range[0],
            frequency <= frequency_range[1],
        )

        frequency = frequency[iis]
        lIW = lIW[:, iis]

    ax.imshow(
        lIW,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=[np.min(frequency), np.max(frequency), 0, np.max(solver.Z)],
        vmin=-40,
    )
    ax.set_xlabel("Frequency [THz]")
    ax.set_ylabel("Distance [m]")
    return ax


def plot_frequency_vs_distance(
    solver,
    frequency_range=None,
    ax=None,
    norm=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    IW = np.fliplr(np.abs(solver.AW) ** 2 / norm)
    frequency = (solver.W - solver.w_0) / 2 / np.pi

    if frequency_range is not None:
        iis = np.logical_and(
            frequency >= frequency_range[0],
            frequency <= frequency_range[1],
        )

        frequency = frequency[iis]
        IW = IW[:, iis]

    ax.imshow(
        IW,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=[np.min(frequency), np.max(frequency), 0, np.max(solver.Z)],
        vmin=0,
    )
    ax.set_xlabel("Frequency [THz]")
    ax.set_ylabel("Distance [m]")
    return ax


def plot_delay_for_distance_slice(
    solver,
    time_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if time_range is None:
        time_range = [np.min(solver.t), np.max(solver.t)]

    if norm is None:
        norm = np.max(np.abs(solver.At[0][:]) ** 2)

    It = np.abs(solver.At) ** 2 / norm

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(solver.t, It[i][:], label=label_i)

    ax.set_xlim(time_range)
    ax.set_xlabel("Delay [ps]")
    ax.set_ylabel("Normalized Power")
    ax.legend()
    return ax


def plot_wavelength_for_distance_slice(
    solver,
    WL_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if WL_range is None:
        WL_range = [
            np.min(c / (solver.W / 2 / np.pi)),
            np.max(c / (solver.W / 2 / np.pi)),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    IW = np.fliplr(np.abs(solver.AW) ** 2 / norm)
    WL = 2 * np.pi * c / solver.W
    WL_asc = np.flip(WL, )
    iio = np.logical_and(
        WL_asc > WL_range[0],
        WL_asc < WL_range[1],
    )

    WL_asc = WL_asc[iio]
    IW = IW[:, iio]

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(WL_asc, IW[i][:], label=label_i)

    ax.set_xlim([np.min(WL_asc), np.max(WL_asc)])
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Normalized Spectral Density")
    ax.legend()
    return ax


def plot_wavelength_for_distance_slice_logarithmic(
    solver,
    WL_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if WL_range is None:
        WL_range = [
            np.min(c / (solver.W / 2 / np.pi)),
            np.max(c / (solver.W / 2 / np.pi)),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    lIW = np.fliplr(
        10
        * np.log10(
            np.abs(solver.AW) ** 2 / norm,
            where=(np.abs(solver.AW) ** 2 > 0),
        )
    )
    WL = 2 * np.pi * c / solver.W
    WL_asc = np.flip(WL, )
    iio = np.logical_and(
        WL_asc > WL_range[0],
        WL_asc < WL_range[1],
    )

    WL_asc = WL_asc[iio]
    lIW = lIW[:, iio]

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(WL_asc, lIW[i][:], label=label_i)

    ax.set_xlim([np.min(WL_asc), np.max(WL_asc)])
    ax.set_ylim(-40)
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Normalized Spectral Density")
    ax.legend()
    return ax


def plot_delay_for_distance_slice_logarithmic(
    solver,
    time_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if time_range is None:
        time_range = [np.min(solver.t), np.max(solver.t)]

    if norm is None:
        norm = np.max(np.abs(solver.At) ** 2)

    lIt = 10 * np.log10(
        np.abs(solver.At) ** 2 / norm,
        where=(np.abs(solver.At) ** 2 > 0),
    )

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(solver.t, lIt[i][:], label=label_i)

    ax.set_xlim(time_range)
    ax.set_ylim(-40)
    ax.set_xlabel("Delay [ps]")
    ax.set_ylabel("Normalized Power")
    ax.legend()
    return ax


def plot_frequency_for_distance_slice(
    solver,
    frequency_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if frequency_range is None:
        frequency_range = [
            np.min((solver.W - solver.w_0) / 2 / np.pi),
            np.max((solver.W - solver.w_0) / 2 / np.pi),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    IW = np.fliplr(np.abs(solver.AW) ** 2 / norm)

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(
            (solver.W - solver.w_0) / 2 / np.pi,
            IW[i][:],
            label=label_i,
        )

    ax.set_xlim(frequency_range)
    ax.set_xlabel("Frequency [Thz]")
    ax.set_ylabel("Normalized Spectral Density")
    ax.legend()
    return ax


def plot_frequency_for_distance_slice_logarithmic(
    solver,
    frequency_range=None,
    ax=None,
    z_slice=None,
    norm=None,
):
    if ax is None:
        ax = plt.gca()

    if frequency_range is None:
        frequency_range = [
            np.min((solver.W - solver.w_0) / 2 / np.pi),
            np.max((solver.W - solver.w_0) / 2 / np.pi),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    lIW = np.fliplr(
        10
        * np.log10(
            np.abs(solver.AW) ** 2 / norm,
            where=(np.abs(solver.AW) ** 2 > 0),
        )
    )

    if z_slice is None:
        iis = [0, -1]
    else:
        iis = [
            np.nonzero(
                np.min(np.abs(solver.Z - z)) == np.abs(solver.Z - z)
            )[0][0]
            for z in z_slice
        ]

    for i in iis:
        label_i = "z = " + str(solver.Z[i]) + "m"
        ax.plot(
            (solver.W - solver.w_0) / 2 / np.pi,
            lIW[i][:],
            label=label_i,
        )

    ax.set_xlim(frequency_range)
    ax.set_ylim(-40)
    ax.set_xlabel("Frequency [Thz]")
    ax.set_ylabel("Normalized Spectral Density")
    ax.legend()
    return ax


def plot_delay_vs_distance_logarithmic(
    solver,
    time_range=None,
    ax=None,
    norm=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if time_range is None:
        time_range = [np.min(solver.t), np.max(solver.t)]

    if norm is None:
        norm = np.max(np.abs(solver.At) ** 2)

    lIT = 10 * np.log10(
        np.abs(solver.At) ** 2 / norm,
        where=(np.abs(solver.At) ** 2 > 0),
    )

    ax.pcolormesh(
        solver.t,
        solver.Z,
        lIT,
        shading="auto",
        vmin=-40,
        cmap=cmap,
    )
    ax.set_xlim(time_range)
    ax.set_xlabel("Delay [ps]")
    ax.set_ylabel("Distance [m]")
    return ax


def plot_delay_vs_distance(
    solver,
    time_range=None,
    ax=None,
    norm=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if time_range is None:
        time_range = [np.min(solver.t), np.max(solver.t)]

    if norm is None:
        norm = np.max(np.abs(solver.At) ** 2)

    lIT = np.abs(solver.At) ** 2 / norm

    ax.pcolormesh(
        solver.t,
        solver.Z,
        lIT,
        shading="auto",
        vmin=0,
        cmap=cmap,
    )
    ax.set_xlim(time_range)
    ax.set_xlabel("Delay [ps]")
    ax.set_ylabel("Distance [m]")
    return ax


def plot_wavelength_vs_distance(
    solver,
    WL_range=None,
    ax=None,
    norm=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if WL_range is None:
        WL_range = [
            np.min(c / (solver.W / 2 / np.pi)),
            np.max(c / (solver.W / 2 / np.pi)),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    IW = np.fliplr(np.abs(solver.AW) ** 2 / norm)
    WL = 2 * np.pi * c / solver.W
    WL_asc = np.flip(WL, )
    iis = np.logical_and(
        WL_asc > WL_range[0],
        WL_asc < WL_range[1],
    )

    WL_asc = WL_asc[iis]
    IW = IW[:, iis]

    interpolator = interp2d(WL_asc, solver.Z, IW)
    newWL = np.linspace(np.min(WL_asc), np.max(WL_asc), IW.shape[1])
    toshow = interpolator(newWL, solver.Z)

    ax.imshow(
        toshow,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=[np.min(WL_asc), np.max(WL_asc), 0, np.max(solver.Z)],
        vmin=0,
    )
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Distance [m]")
    return ax


def plot_wavelength_vs_distance_logarithmic(
    solver,
    WL_range=None,
    ax=None,
    norm=None,
    cmap="magma",
):
    if ax is None:
        ax = plt.gca()

    if WL_range is None:
        WL_range = [
            np.min(c / (solver.W / 2 / np.pi)),
            np.max(c / (solver.W / 2 / np.pi)),
        ]

    if norm is None:
        norm = np.max(np.abs(solver.AW) ** 2)

    lIW = np.fliplr(
        10
        * np.log10(
            np.abs(solver.AW) ** 2 / norm,
            where=(np.abs(solver.AW) ** 2 > 0),
        )
    )
    WL = 2 * np.pi * c / solver.W
    WL_asc = np.flip(WL, )
    iis = np.logical_and(
        WL_asc > WL_range[0],
        WL_asc < WL_range[1],
    )

    WL_asc = WL_asc[iis]
    lIW = lIW[:, iis]

    interpolator = interp2d(WL_asc, solver.Z, lIW)
    newWL = np.linspace(np.min(WL_asc), np.max(WL_asc), lIW.shape[1])
    toshow = interpolator(newWL, solver.Z)

    ax.imshow(
        toshow,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=[np.min(WL_asc), np.max(WL_asc), 0, np.max(solver.Z)],
        vmin=-40,
    )
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Distance [m]")
    return ax


def quick_plot(solution):
    """Plot the two native default GNLSE solution views."""

    plt.suptitle("GNLSE solution")

    plt.subplot(1, 2, 1)
    plot_wavelength_vs_distance(solution)

    plt.subplot(1, 2, 2)
    plot_delay_vs_distance(solution)

    plt.show()


__all__ = [
    "plot_frequency_vs_distance",
    "plot_frequency_vs_distance_logarithmic",
    "plot_delay_for_distance_slice",
    "plot_delay_for_distance_slice_logarithmic",
    "plot_wavelength_for_distance_slice",
    "plot_wavelength_for_distance_slice_logarithmic",
    "plot_frequency_for_distance_slice",
    "plot_frequency_for_distance_slice_logarithmic",
    "plot_delay_vs_distance",
    "plot_delay_vs_distance_logarithmic",
    "plot_wavelength_vs_distance",
    "plot_wavelength_vs_distance_logarithmic",
    "quick_plot",
]
