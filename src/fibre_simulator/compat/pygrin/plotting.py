"""Faithful plotting boundary for the pinned MIT ``pygrin`` snapshot."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from .model import cardinal_points


def plot_principal_planes(n_0, pitch, length, diameter):
    FF, FL, FPP, SPP, SL, BF = cardinal_points(n_0, pitch, length)
    radius = diameter / 2

    rect = patches.Rectangle(
        (FL, -radius),
        length,
        diameter,
        lw=0,
        facecolor="lightgray",
        alpha=0.3,
    )

    plt.axes().add_patch(rect)
    plt.plot([FL, SL], [0, 0], lw=0.5, color="black")

    if np.abs(FPP) < 10 * length:
        plt.plot([FPP, FPP], [-radius, radius], ":k")
        plt.annotate("H ", xy=(FPP, -radius), ha="right", fontsize=16)

    if np.abs(SPP) < 10 * length:
        plt.plot([SPP, SPP], [-radius, radius], ":k")
        plt.annotate(" H'", xy=(SPP, -radius), ha="left", fontsize=16)

    if np.abs(FF) < 10 * length:
        plt.scatter([FF], [0], s=50, color="black")
        plt.annotate("f ", xy=(FF, 0), ha="right", fontsize=16)

    if np.abs(BF) < 10 * length:
        plt.scatter([BF], [0], s=50, color="black")
        plt.annotate(" f'", xy=(BF, 0), ha="left", fontsize=16)

    plt.title(r"pitch=%.2f, n$_0$=%.3f" % (pitch, n_0))


__all__ = ("plot_principal_planes",)
