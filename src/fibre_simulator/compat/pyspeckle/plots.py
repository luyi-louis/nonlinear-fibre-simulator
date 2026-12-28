"""Matplotlib plots faithfully ported from the pinned ``pyspeckle`` source."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .analysis import local_contrast
from .helpers import _sqrt_matrix


def _pdf_bar(values, bins, title, color=None):
    pdf, edges = np.histogram(values, bins=bins, density=True)
    width = 0.7 * (edges[1] - edges[0])
    center = (edges[:-1] + edges[1:]) / 2
    plt.bar(center, pdf, align="center", width=width, color=color)
    plt.title(title)
    return center, pdf


def statistics_plot(x, initialize=True):
    ndim = np.ndim(x)
    if ndim not in (1, 2):
        raise ValueError(
            "statistics_plot needs a 1D or 2D pattern; "
            "use slice_plot for a volume."
        )

    try:
        y = x.compressed()
    except AttributeError:
        y = x

    ave = np.mean(y)
    std = np.std(y)

    if initialize:
        plt.subplots(2, 2, figsize=(14, 12))

    plt.subplot(2, 2, 1)
    if ndim == 1:
        plt.plot(x, ".", markersize=2)
        plt.title("Speckle Irradiance, Contrast K=%.2f" % (std / ave))
        plt.ylabel("Irradiance")
    else:
        mymap = plt.get_cmap("gray").with_extremes(bad="blue")
        plt.imshow(_sqrt_matrix(x), cmap=mymap)
        plt.title("Sqrt() of Speckle Irradiance")
        plt.ylabel("Position (pixels)")
    plt.xlabel("Position (pixels)")

    plt.subplot(2, 2, 2)
    center, pdf = _pdf_bar(
        y,
        30,
        "Average = %.2f, Standard Deviation = %.2f" % (ave, std),
        color="gray",
    )
    plt.xlabel("Irradiance (gray level/pixel)")
    plt.ylabel(r"Probability Distribution Function, $p_I(i)$")

    plt.subplot(2, 2, 3)
    if ndim == 1:
        psd = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
        freq = np.fft.fftshift(np.fft.fftfreq(len(x)))
        plt.semilogy(freq, psd, lw=0.5)
        plt.title("Power Spectral Density")
        plt.ylabel("PSD")
        plt.xlim(-0.5, 0.5)
    else:
        plt.gca().set_aspect("equal")
        psd = 2 * np.log(abs(np.fft.fftshift(np.fft.fft2(x))))
        plt.imshow(
            psd,
            cmap=plt.get_cmap("gray").with_extremes(bad="blue"),
            extent=[-0.5, 0.5, -0.5, 0.5],
        )
        plt.title("Log() of Power Spectral Density")
        plt.ylabel("Spatial Frequency (1/pixels)")
    plt.xlabel("Spatial Frequency (1/pixels)")

    plt.subplot(2, 2, 4)
    plt.semilogy(center, pdf, "r.")
    plt.title("Speckle Contrast, K=%.3f" % (std / ave))
    plt.xlabel("Irradiance")
    plt.ylabel(r"Probability Distribution Function, $p_I(i)$")


def local_contrast_plot(x, kernel):
    ndim = np.ndim(x)
    if ndim not in (1, 2):
        raise ValueError("local_contrast_plot needs a 1D or 2D pattern.")

    C, K = local_contrast(x, kernel)

    plt.subplots(2, 2, figsize=(14, 12))

    plt.subplot(221)
    if ndim == 1:
        plt.plot(x, ".", markersize=2)
        plt.ylabel("Irradiance")
    else:
        plt.imshow(_sqrt_matrix(x), cmap="gray")
        plt.ylabel("Position (pixels)")
    plt.xlabel("Position (pixels)")
    plt.title("Speckle Realization, Overall Contrast=%0.2f" % K)

    plt.subplot(222)
    _pdf_bar(x, 30, "PDF of Speckle Realization")
    plt.xlabel("Gray level, g")
    plt.ylabel("PDF")

    plt.subplot(223)
    if ndim == 1:
        plt.plot(
            np.arange(len(C)) + (len(kernel) - 1) / 2,
            C,
            ".",
            markersize=2,
        )
        plt.ylabel("Local contrast, C")
    else:
        plt.imshow(_sqrt_matrix(C), cmap="gray")
        plt.ylabel("Position (pixels)")
    plt.xlabel("Position (pixels)")
    plt.title("Local speckle contrast")

    plt.subplot(224)
    _pdf_bar(C, 20, "PDF of Local Speckle Contrast")
    plt.xlabel("Local contrast, C")
    plt.ylabel("PDF")


def slice_plot(data, x, y, z, initialize=True, show_sqrt=True):
    mymap = plt.get_cmap("gray").with_extremes(bad="blue")

    if initialize:
        plt.subplots(2, 2, figsize=(9, 9))

    plt.subplot(2, 2, 1)
    plt.gca().set_aspect("equal")
    zz = data[:, :, z]
    if show_sqrt:
        zz = _sqrt_matrix(zz)
    plt.imshow(zz, cmap=mymap)
    plt.title("Constant Z=%d values" % z)
    plt.xlabel("X Position (pixels)")
    plt.ylabel("Y Position (pixels)")

    plt.subplot(2, 2, 2)
    plt.gca().set_aspect("equal")
    yy = data[:, y, :]
    if show_sqrt:
        yy = _sqrt_matrix(yy)
    plt.imshow(yy, cmap=mymap)
    plt.title("Constant Y=%d values" % y)
    plt.xlabel("X Position (pixels)")
    plt.ylabel("Z Position (pixels)")

    plt.subplot(2, 2, 3)
    plt.gca().set_aspect("equal")
    xx = data[x, :, :]
    if show_sqrt:
        xx = _sqrt_matrix(xx)
    plt.imshow(xx, cmap=mymap)
    plt.title("Constant X=%d values" % x)
    plt.xlabel("Y Position (pixels)")
    plt.ylabel("Z Position (pixels)")

    plt.subplot(2, 2, 4)
    plt.gca().axis("off")


__all__ = ("statistics_plot", "local_contrast_plot", "slice_plot")
