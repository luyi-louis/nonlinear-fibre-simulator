"""Bounded faithful ports from MIT ``laserbeamsize.display``."""

import numpy as np
import numpy.typing as npt
import matplotlib.image
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from .analysis import beam_size
from .background import iso_background, subtract_iso_background
from .image_tools import (
    axes_arrays,
    crop_image_to_integration_rect,
    crop_image_to_rect,
    ellipse_arrays,
    major_axis_arrays,
    minor_axis_arrays,
    rotated_rect_arrays,
)


__all__ = (
    "beam_ellipticity",
    "plot_beam_diagram",
    "plot_image_analysis",
    "plot_image_and_fit",
    "plot_image_montage",
)


def beam_ellipticity(
    d_major: float, d_minor: float
) -> tuple[float, float]:
    """Return the native ellipticity and RMS-equivalent diameter."""
    if d_minor < d_major:
        ellipticity = d_minor / d_major
    elif d_major < d_minor:
        ellipticity = d_major / d_minor
    else:
        ellipticity = 1

    d_circular = np.sqrt((d_major**2 + d_minor**2) / 2)

    return ellipticity, d_circular


def plot_beam_diagram() -> None:
    """Draw the native static astigmatic-beam diagram."""
    phi = np.radians(30)
    xc, yc, d_major, d_minor = 0, 0, 50, 25

    plt.subplots(1, 1, figsize=(6, 6))
    plt.gca().set_aspect("equal")

    xp, yp = ellipse_arrays(xc, yc, d_major, d_minor, phi)
    plt.plot(xp, yp, "k", lw=2)

    scale = 1
    diameters = 3
    rect_major = d_major * diameters
    rect_minor = d_minor * diameters
    xp, yp = rotated_rect_arrays(
        xc, yc, rect_major, rect_minor, phi
    ) * scale
    plt.plot(xp, yp, ":b", lw=2)

    sint = np.sin(phi) / 2
    cost = np.cos(phi) / 2
    plt.plot(
        [xc - d_major * cost, xc + d_major * cost],
        [yc + d_major * sint, yc - d_major * sint],
        ":b",
    )
    plt.plot(
        [xc + d_minor * sint, xc - d_minor * sint],
        [yc + d_minor * cost, yc - d_minor * cost],
        ":r",
    )

    plt.annotate(
        "x",
        xy=(-25, 0),
        xytext=(25, 0),
        arrowprops={"arrowstyle": "<-"},
        va="center",
        fontsize=16,
    )
    plt.annotate(
        "y",
        xy=(0, 25),
        xytext=(0, -25),
        arrowprops={"arrowstyle": "<-"},
        ha="center",
        fontsize=16,
    )
    plt.annotate(r"$\phi$", xy=(13, -2.5), fontsize=16)
    plt.annotate(
        "",
        xy=(15.5, 0),
        xytext=(14, -8.0),
        arrowprops={
            "arrowstyle": "<-",
            "connectionstyle": "arc3, rad=-0.2",
        },
    )
    plt.annotate(
        r"$d_{major}$", xy=(-17, 7), color="blue", fontsize=16
    )
    plt.annotate(
        r"$d_{minor}$", xy=(-4, -8), color="red", fontsize=16
    )

    plt.xlim(-30, 30)
    plt.ylim(30, -30)
    plt.axis("off")


def plot_visible_dotted_line(
    xpts: npt.NDArray[np.floating], ypts: npt.NDArray[np.floating]
) -> None:
    """Draw the native white-under-black dotted line."""
    plt.plot(
        xpts,
        ypts,
        color="white",
        linewidth=1,
        solid_capstyle="round",
    )
    plt.plot(
        xpts,
        ypts,
        color="black",
        linewidth=1,
        linestyle=(0, (3, 2)),
        solid_capstyle="round",
    )


def set_zero_to_lightgray(
    cmap_name: str, min_val: float, max_val: float
) -> mcolors.ListedColormap:
    """Return the native sampled colormap with its selected bin grey."""
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(0, 1, 256))

    idx = 0
    if min_val < 0 <= max_val:
        idx = int(256 * abs(min_val) / (max_val - min_val))
    idx = int(np.clip(idx, 0, len(colors) - 1))

    colors[idx] = [0.827, 0.827, 0.827, 1.0]

    return mcolors.ListedColormap(colors)


def _format_beam_title(
    d_major: float | None,
    d_minor: float | None,
    units: str,
    z: float | None = None,
) -> str:
    """Return the native standardized beam-diameter title."""

    def _fmt(val, label):
        if val is None or (
            isinstance(val, (float, np.floating)) and np.isnan(val)
        ):
            return f"{label} fail"
        if units == "mm":
            return f"{label}={val:.2f}{units}"
        return f"{label}={val:.0f}{units}"

    s1 = _fmt(d_major, "$d_{major}$")
    s2 = _fmt(d_minor, "$d_{minor}$")
    s = f"{s1}, {s2}"

    if z is None:
        return s

    return f"z={z * 1e3:.0f}mm, {s}"


def _prepare_beam_analysis(
    image: np.ndarray,
    corner_fraction: float,
    nT: float,
    iso_noise: bool,
    **kwargs,
) -> tuple[float, float, float, float, float | None, float]:
    """Run the native filtered beam-size analysis setup."""
    diameters = kwargs.get("mask_diameters", 3)

    beamsize_keys = ["mask_diameters", "max_iter", "phi_fixed"]
    bs_args = dict((k, kwargs[k]) for k in beamsize_keys if k in kwargs)
    bs_args["iso_noise"] = iso_noise
    bs_args["nT"] = nT
    bs_args["corner_fraction"] = corner_fraction

    xc_px, yc_px, d_major_px, d_minor_px, phi = beam_size(
        image, **bs_args
    )

    return diameters, xc_px, yc_px, d_major_px, d_minor_px, phi


def _setup_scale_and_labels(
    pixel_size: float | None, units: str
) -> tuple[float, str, str]:
    """Return the native image scale, axis label and unit string."""
    if pixel_size is None:
        scale: float = 1
        unit_str = "px"
    else:
        scale = pixel_size
        unit_str = units

    label = "Distance from Center [%s]" % unit_str
    return scale, label, unit_str


def _crop_image_if_needed(
    o_image: np.ndarray,
    xc_px: float,
    yc_px: float,
    d_major_px: float,
    d_minor_px: float | None,
    phi: float,
    crop: bool | list,
    scale: float,
    diameters: float,
) -> tuple[np.ndarray, float, float]:
    """Apply the native explicit or integration-rectangle crop branch."""
    if isinstance(crop, list):
        ymin = yc_px - crop[0] / 2 / scale
        ymax = yc_px + crop[0] / 2 / scale
        xmin = xc_px - crop[1] / 2 / scale
        xmax = xc_px + crop[1] / 2 / scale
        cropped, new_xc, new_yc = crop_image_to_rect(
            o_image, xc_px, yc_px, xmin, xmax, ymin, ymax
        )
        if cropped is None or new_xc is None or new_yc is None:
            return o_image, xc_px, yc_px
        return cropped, new_xc, new_yc

    if crop:
        return crop_image_to_integration_rect(
            o_image,
            xc_px,
            yc_px,
            d_major_px,
            d_minor_px,
            phi,
            diameters,
        )

    return o_image, xc_px, yc_px


def _draw_beam_overlays(
    xc_px: float,
    yc_px: float,
    d_major_px: float,
    d_minor_px: float | None,
    phi: float,
    diameters: float,
    scale: float,
) -> None:
    """Draw the native ellipse, integration rectangle and beam axes."""
    rect_minor_px = None
    rect_major_px = d_major_px * diameters - 0.5

    if d_minor_px is not None:
        rect_minor_px = d_minor_px * diameters - 0.5

        xp_px, yp_px = ellipse_arrays(
            xc_px, yc_px, d_major_px, d_minor_px, phi
        )
        plot_visible_dotted_line(
            (xp_px - xc_px) * scale, (yp_px - yc_px) * scale
        )

        xp_px, yp_px = rotated_rect_arrays(
            xc_px - 0.5,
            yc_px - 0.5,
            rect_major_px,
            rect_minor_px,
            phi,
        )
        plot_visible_dotted_line(
            (xp_px - xc_px) * scale, (yp_px - yc_px) * scale
        )

    xp1_px, yp1_px, xp2_px, yp2_px = axes_arrays(
        xc_px, yc_px, rect_major_px, rect_minor_px, phi
    )

    plot_visible_dotted_line(
        (xp1_px - xc_px) * scale, (yp1_px - yc_px) * scale
    )
    if d_minor_px is not None and xp2_px is not None and yp2_px is not None:
        plot_visible_dotted_line(
            (xp2_px - xc_px) * scale, (yp2_px - yc_px) * scale
        )


def _plot_image_with_beam_overlay(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    d_major_px: float,
    d_minor_px: float | None,
    phi: float,
    diameters: float,
    scale: float,
    label: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str | None = None,
    colorbar: bool = True,
) -> matplotlib.image.AxesImage:
    """Display an image with the native beam-overlay composition."""
    v_px, h_px = image.shape
    extent = (
        -xc_px * scale,
        (h_px - xc_px) * scale,
        (v_px - yc_px) * scale,
        -yc_px * scale,
    )

    if vmax is None:
        vmax = image.max()
    if vmin is None:
        vmin = image.min()

    ccmap = set_zero_to_lightgray(cmap, vmin, vmax).with_extremes(
        bad="black"
    )

    im = plt.imshow(
        image, extent=extent, cmap=ccmap, vmax=vmax, vmin=vmin
    )
    plt.xlabel(label)
    plt.ylabel(label)

    _draw_beam_overlays(
        xc_px,
        yc_px,
        d_major_px,
        d_minor_px,
        phi,
        diameters,
        scale,
    )

    plt.xlim(-xc_px * scale, (h_px - xc_px) * scale)
    plt.ylim((v_px - yc_px) * scale, -yc_px * scale)

    if title:
        plt.title(title)

    if colorbar:
        plt.colorbar(im, fraction=0.046 * v_px / h_px, pad=0.04)

    return im


def plot_image_and_fit(
    o_image: np.ndarray,
    pixel_size: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    units: str = "µm",
    crop: bool | list = False,
    colorbar: bool = False,
    cmap: str = "gist_ncar",
    corner_fraction: float = 0.035,
    nT: float = 3,
    iso_noise: bool = True,
    **kwargs,
) -> tuple[float, float, float, float | None, float]:
    """Plot an analyzed image with its fitted beam geometry."""
    diameters, xc_px, yc_px, d_major_px, d_minor_px, phi = (
        _prepare_beam_analysis(
            o_image, corner_fraction, nT, iso_noise, **kwargs
        )
    )

    scale, label, unit_str = _setup_scale_and_labels(pixel_size, units)

    image, xc_px, yc_px = _crop_image_if_needed(
        o_image,
        xc_px,
        yc_px,
        d_major_px,
        d_minor_px,
        phi,
        crop,
        scale,
        diameters,
    )

    working_image = subtract_iso_background(
        image,
        corner_fraction=corner_fraction,
        nT=nT,
        iso_noise=iso_noise,
    )

    d_major = d_major_px * scale
    d_minor = d_minor_px * scale if d_minor_px is not None else None

    title = _format_beam_title(d_major, d_minor, unit_str)

    _plot_image_with_beam_overlay(
        working_image,
        xc_px,
        yc_px,
        d_major_px,
        d_minor_px,
        phi,
        diameters,
        scale,
        label,
        cmap,
        vmin,
        vmax,
        title=title,
        colorbar=colorbar,
    )

    if d_minor_px is not None:
        ds = d_minor_px * scale
    else:
        ds = None

    return xc_px * scale, yc_px * scale, d_major_px * scale, ds, phi


def plot_image_analysis(
    o_image: np.ndarray,
    title: str = "Original",
    pixel_size: float | None = None,
    units: str = "µm",
    crop: bool | list = False,
    cmap: str = "gist_ncar",
    corner_fraction: float = 0.035,
    nT: float = 3,
    iso_noise: bool = True,
    **kwargs,
) -> None:
    """Create the native four-panel visual report for image fitting."""
    diameters, xc_px, yc_px, d_major_px, d_minor_px, phi = (
        _prepare_beam_analysis(
            o_image, corner_fraction, nT, iso_noise, **kwargs
        )
    )

    scale, label, units_str = _setup_scale_and_labels(pixel_size, units)

    image, xc_px, yc_px = _crop_image_if_needed(
        o_image,
        xc_px,
        yc_px,
        d_major_px,
        d_minor_px,
        phi,
        crop,
        scale,
        diameters,
    )

    working_image = subtract_iso_background(
        image,
        corner_fraction=corner_fraction,
        nT=nT,
        iso_noise=iso_noise,
    )
    bkgnd, _ = iso_background(
        image, corner_fraction=corner_fraction, nT=nT
    )

    min_ = image.min()
    max_ = image.max()
    vv_px, hh_px = image.shape

    v_s = vv_px * scale
    h_s = hh_px * scale
    r_major_s = d_major_px * scale / 2

    plt.subplots(2, 2, figsize=(12, 12))
    plt.subplots_adjust(right=1.0)

    ccmap = set_zero_to_lightgray(cmap, min_, max_).with_extremes(
        bad="black"
    )

    plt.subplot(2, 2, 1)
    im = plt.imshow(image, cmap=ccmap)
    plt.colorbar(im, fraction=0.046 * v_s / h_s, pad=0.04)
    plt.clim(min_, max_)
    plt.xlabel("Position [px]")
    plt.ylabel("Position [px]")
    plt.title(title + ", center at (%.0f, %.0f) px" % (xc_px, yc_px))

    plt.subplot(2, 2, 2)

    d_major = d_major_px * scale if d_major_px is not None else None
    d_minor = d_minor_px * scale if d_minor_px is not None else None
    work_title = _format_beam_title(d_major, d_minor, units_str)

    _plot_image_with_beam_overlay(
        working_image,
        xc_px,
        yc_px,
        d_major_px,
        d_minor_px,
        phi,
        diameters,
        scale,
        label,
        cmap,
        vmin=None,
        vmax=None,
        title=work_title,
        colorbar=True,
    )

    extra = 1.03

    rect_major_px = d_major_px * diameters
    _, _, z_major, s_major_px = major_axis_arrays(
        image, xc_px, yc_px, rect_major_px, phi
    )
    a_major = (
        np.sqrt(8 / np.pi)
        / d_major_px
        * abs(
            np.sum(z_major - bkgnd)
            * (s_major_px[1] - s_major_px[0])
        )
    )

    a_minor: float = 0
    z_minor = np.array([0])
    s_minor_px = np.array([0])
    r_minor_s: float = 0
    if d_minor_px is not None:
        r_minor_s = d_minor_px * scale / 2
        rect_minor_px = d_minor_px * diameters
        _, _, z_minor, s_minor_px = minor_axis_arrays(
            image, xc_px, yc_px, rect_minor_px, phi
        )
        a_minor = (
            np.sqrt(8 / np.pi)
            / d_minor_px
            * abs(
                np.sum(z_minor - bkgnd)
                * (s_minor_px[1] - s_minor_px[0])
            )
        )

    baseline = (
        float(a_major) * np.exp(-2 * (diameters / 2) ** 2) + bkgnd
    )
    base_e2 = float(a_major) * np.exp(-2) + bkgnd

    z_min = 0
    z_max = (
        np.max([a_major, np.max(z_major), a_minor, np.max(z_minor)])
        * extra
        + baseline
    )

    plt.subplot(2, 2, 3)
    plt.plot(s_major_px * scale, z_major, "sb", markersize=2)
    plt.plot(s_major_px * scale, z_major, "-b", lw=0.5)
    z_values = bkgnd + a_major * np.exp(
        -8 * (s_major_px / d_major_px) ** 2
    )
    plt.plot(s_major_px * scale, z_values, "k")
    plt.text(0, bkgnd + a_major, "  Gaussian Fit")
    plt.annotate(
        "",
        (-r_major_s, base_e2),
        (r_major_s, base_e2),
        arrowprops={"arrowstyle": "<->"},
    )
    if r_major_s < max(s_major_px) * scale / 2:
        plt.text(
            r_major_s,
            base_e2,
            "  $d_{major}$=%.0f %s" % (2 * r_major_s, units_str),
            va="center",
            ha="left",
        )
    else:
        plt.text(
            0,
            1.1 * base_e2,
            "$d_{major}$=%.0f %s" % (2 * r_major_s, units_str),
            va="bottom",
            ha="center",
        )
    plt.xlabel("Distance from Center [%s]" % units_str)
    plt.ylabel("Pixel Value")
    plt.title("Major Axis")
    plt.ylim(z_min, z_max)
    plt.xlim(min(s_major_px) * scale, max(s_major_px) * scale)

    if d_minor_px is not None:
        plt.subplot(2, 2, 4)
        plt.plot(s_minor_px * scale, z_minor, "sb", markersize=2)
        plt.plot(s_minor_px * scale, z_minor, "-b", lw=0.5)
        z_values = bkgnd + a_minor * np.exp(
            -8 * (s_minor_px / d_minor_px) ** 2
        )
        plt.plot(s_minor_px * scale, z_values, "k")
        plt.annotate(
            "",
            (-r_minor_s, base_e2),
            (r_minor_s, base_e2),
            arrowprops={"arrowstyle": "<->"},
        )
        if r_minor_s < max(s_minor_px) * scale / 2:
            plt.text(
                r_minor_s,
                base_e2,
                "  $d_{minor}$=%.0f %s" % (2 * r_minor_s, units_str),
                va="center",
                ha="left",
            )
        else:
            plt.text(
                0,
                1.1 * base_e2,
                "$d_{minor}$=%.0f %s" % (2 * r_minor_s, units_str),
                va="bottom",
                ha="center",
            )

        plt.text(0, bkgnd + a_minor, "  Gaussian Fit")
        plt.xlabel("Distance from Center [%s]" % units_str)
        plt.ylabel("Pixel Value")
        plt.title("Minor Axis")
        plt.ylim(z_min, z_max)
        plt.xlim(min(s_minor_px) * scale, max(s_minor_px) * scale)

    else:
        plt.subplot(2, 2, 4)
        plt.text(0.5, 0.5, "Fit failed.", ha="center", va="center")

    plt.subplots_adjust(wspace=0.3)


def plot_image_montage(
    images: list[np.ndarray],
    z: npt.NDArray[np.floating] | None = None,
    cols: int = 3,
    pixel_size: float | None = None,
    vmax: float | None = None,
    vmin: float | None = None,
    units: str = "µm",
    crop: bool | list = False,
    cmap: str = "gist_ncar",
    corner_fraction: float = 0.035,
    nT: float = 3,
    iso_noise: bool = True,
    **kwargs,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Create the native montage and return its major/minor diameters."""
    d_major = np.zeros(len(images))
    d_minor = np.zeros(len(images))

    rows = (len(images) - 1) // cols + 1

    if pixel_size is None:
        units = "px"

    plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))

    for i, im in enumerate(images):
        plt.subplot(rows, cols, i + 1)

        cb = vmax is not None and (i + 1 == cols)

        _, _, d_major[i], d_minor[i], _ = plot_image_and_fit(
            im,
            pixel_size=pixel_size,
            vmax=vmax,
            vmin=vmin,
            units=units,
            crop=crop,
            cmap=cmap,
            corner_fraction=corner_fraction,
            nT=nT,
            iso_noise=iso_noise,
            colorbar=cb,
            **kwargs,
        )

        if z is None:
            title = _format_beam_title(d_major[i], d_minor[i], units)
        else:
            title = _format_beam_title(
                d_major[i], d_minor[i], units, z=z[i]
            )

        plt.title(title)

        if i % cols:
            plt.ylabel("")
            if isinstance(crop, list):
                plt.yticks([])

        if i < (rows - 1) * cols:
            plt.xlabel("")
            if isinstance(crop, list):
                plt.xticks([])

    for i in range(len(images), rows * cols):
        plt.subplot(rows, cols, i + 1)
        plt.axis("off")

    return d_major, d_minor
