"""MIT-licensed image-line helpers faithful to ``laserbeamsize`` 2.5.0."""

import numpy as np
import numpy.typing as npt
from numpy import ma
import scipy.ndimage  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.colors import LinearSegmentedColormap


NOISE_TYPES = (
    "poisson",
    "gaussian",
    "normal",
    "flat",
    "uniform",
    "constant",
)


__all__ = (
    "NOISE_TYPES",
    "line",
    "rotate_points",
    "values_along_line",
    "_image_arrays",
    "major_axis_arrays",
    "minor_axis_arrays",
    "rotate_image",
    "rotated_rect_arrays",
    "axes_arrays",
    "ellipse_arrays",
    "create_test_image",
    "crop_image_to_rect",
    "crop_image_to_integration_rect",
    "create_cmap",
    "create_plus_minus_cmap",
)


def line(
    r0: int, c0: int, r1: int, c1: int
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return pixel coordinates on the line between two points."""

    steep = abs(r1 - r0) > abs(c1 - c0)

    if steep:
        r0, c0 = c0, r0
        r1, c1 = c1, r1

    if c0 > c1:
        c0, c1 = c1, c0
        r0, r1 = r1, r0

    dr = abs(r1 - r0)
    dc = c1 - c0
    error = dc // 2
    r = r0

    if r0 < r1:
        step = 1
    else:
        step = -1

    rr = []
    cc = []

    for c in range(c0, c1 + 1):
        if steep:
            rr.append(c)
            cc.append(r)
        else:
            rr.append(r)
            cc.append(c)

        error -= dr
        if error < 0:
            r += step
            error += dc

    return np.array(rr), np.array(cc)


def rotate_points(
    x: float | npt.NDArray[np.floating],
    y: float | npt.NDArray[np.floating],
    x0: float,
    y0: float,
    phi: float,
) -> tuple[
    float | npt.NDArray[np.floating],
    float | npt.NDArray[np.floating],
]:
    """Rotate points around ``(x0, y0)`` in image coordinates."""

    xp = x - x0
    yp = y - y0

    s = np.sin(-phi)
    c = np.cos(-phi)

    xf = xp * c - yp * s
    yf = xp * s + yp * c

    xf += x0
    yf += y0

    return xf, yf


def values_along_line(
    image: np.ndarray, x0: float, y0: float, x1: float, y1: float
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """Return coordinates, values, and distances along an image line."""

    height, width = image.shape

    rr_full, cc_full = line(round(y0), round(x0), round(y1), round(x1))

    total_distance = np.hypot(x1 - x0, y1 - y0)

    if total_distance > 0:
        s = np.linspace(0, 1, len(rr_full))
        d_full = (s - 0.5) * total_distance
    else:
        d_full = np.zeros(len(rr_full))

    valid_bounds = (
        (rr_full >= 0)
        & (rr_full < height)
        & (cc_full >= 0)
        & (cc_full < width)
    )

    rr = rr_full[valid_bounds]
    cc = cc_full[valid_bounds]
    d = d_full[valid_bounds]

    z = image[rr, cc]

    if np.ma.is_masked(z):
        valid = ~z.mask
        cc = cc[valid]
        rr = rr[valid]
        d = d[valid]
        z = z.data[valid]

    return cc.astype(float), rr.astype(float), np.asarray(z, dtype=float), d


def _image_arrays(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    line_length_px: float,
    phi: float,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """Return values along an image axis at ``phi``."""

    r_px = line_length_px / 2
    rx_px = r_px * np.cos(phi)
    ry_px = -r_px * np.sin(phi)

    x_start = xc_px - rx_px
    x_end = xc_px + rx_px
    y_start = yc_px - ry_px
    y_end = yc_px + ry_px
    return values_along_line(image, x_start, y_start, x_end, y_end)


def major_axis_arrays(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    line_length_px: float,
    phi: float,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """Return values along the major image axis."""

    return _image_arrays(image, xc_px, yc_px, line_length_px, phi)


def minor_axis_arrays(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    line_length_px: float,
    phi: float,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """Return values along the minor image axis."""

    return _image_arrays(
        image, xc_px, yc_px, line_length_px, phi + np.pi / 2
    )


def rotate_image(
    original: np.ndarray, x0: float, y0: float, phi: float
) -> np.ndarray:
    """Rotate an image while retaining a designated center point."""

    if phi is None:
        return original

    cy, cx = (np.array(original.shape) - 1) / 2.0

    rotated = scipy.ndimage.rotate(original, np.degrees(phi), order=1)

    ry, rx = (np.array(rotated.shape) - 1) / 2.0

    new_x0, new_y0 = rotate_points(x0, y0, cx, cy, phi)
    new_x0 += rx - cx
    new_y0 += ry - cy

    voff = int(new_y0 - y0)
    hoff = int(new_x0 - x0)

    ov, oh = original.shape
    rv, rh = rotated.shape

    rv1 = max(voff, 0)
    sv1 = max(-voff, 0)
    vlen = min(voff + ov, rv) - rv1

    rh1 = max(hoff, 0)
    sh1 = max(-hoff, 0)
    hlen = min(hoff + oh, rh) - rh1

    s = np.full_like(original, 0)
    sv1_end = sv1 + vlen
    sh1_end = sh1 + hlen
    rv1_end = rv1 + vlen
    rh1_end = rh1 + hlen
    s[sv1:sv1_end, sh1:sh1_end] = rotated[
        rv1:rv1_end, rh1:rh1_end
    ]
    return s


def rotated_rect_arrays(
    xc_px: float,
    yc_px: float,
    d_major: float,
    d_minor: float,
    phi: float,
) -> npt.NDArray[np.floating]:
    """Return the rotated corners of a closed rectangle."""

    rx = d_major / 2
    ry = d_minor / 2

    x = np.array([-rx, -rx, +rx, +rx, -rx]) + xc_px
    y = np.array([-ry, +ry, +ry, -ry, -ry]) + yc_px

    x_rot, y_rot = rotate_points(x, y, xc_px, yc_px, phi)

    return np.array([x_rot, y_rot])


def axes_arrays(
    xc_px: float,
    yc_px: float,
    d_major: float,
    d_minor: float | None,
    phi: float,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating] | None,
    npt.NDArray[np.floating] | None,
]:
    """Return the major and optional minor axes of an ellipse."""

    rx = d_major / 2
    x = np.array([-rx, rx]) + xc_px
    y = np.array([0, 0]) + yc_px
    xr1, yr1 = rotate_points(x, y, xc_px, yc_px, phi)
    x_rot1, y_rot1 = np.asarray(xr1), np.asarray(yr1)

    if d_minor is None:
        return x_rot1, y_rot1, None, None

    ry = d_minor / 2
    x = np.array([0, 0]) + xc_px
    y = np.array([-ry, ry]) + yc_px
    xr2, yr2 = rotate_points(x, y, xc_px, yc_px, phi)
    x_rot2, y_rot2 = np.asarray(xr2), np.asarray(yr2)

    return x_rot1, y_rot1, x_rot2, y_rot2


def ellipse_arrays(
    xc_px: float,
    yc_px: float,
    d_major: float,
    d_minor: float,
    phi: float,
    npoints: int = 200,
) -> npt.NDArray[np.floating]:
    """Return points on a rotated ellipse."""

    t = np.linspace(0, 2 * np.pi, npoints)
    a = d_major / 2 * np.cos(t)
    b = d_minor / 2 * np.sin(t)
    xp = xc_px + a * np.cos(phi) - b * np.sin(phi)
    yp = yc_px - a * np.sin(phi) - b * np.cos(phi)
    return np.array([xp, yp])


def create_test_image(
    h: int,
    v: int,
    xc_px: float,
    yc_px: float,
    d_major: float,
    d_minor: float,
    phi: float,
    noise: float = 0,
    ntype: str = "poisson",
    max_value: int = 255,
    rng: np.random.Generator | int | None = None,
) -> npt.NDArray[np.floating] | npt.NDArray[np.unsignedinteger]:
    """Create a synthetic Gaussian elliptical beam image."""

    if max_value < 0 or max_value >= 2**16:
        raise ValueError("max_value must be positive and less than 65535")

    if not isinstance(h, int) or h <= 0:
        raise ValueError("number of columns must be positive")

    if not isinstance(v, int) or v <= 0:
        raise ValueError("number of rows must be positive")

    if phi is not None and abs(phi) > 2.1 * np.pi:
        raise ValueError("the angle phi should be in radians!")

    if ntype not in NOISE_TYPES:
        raise ValueError(
            "ntype must be one of %s, not '%s'"
            % (", ".join(NOISE_TYPES), ntype)
        )

    if noise < 0:
        raise ValueError("noise must be non-negative")

    scale = max_value - 3 * noise
    if scale <= 0:
        raise ValueError(
            "noise=%g leaves no room for the beam when max_value=%g; "
            "noise must be less than max_value/3=%g"
            % (noise, max_value, max_value / 3)
        )

    rx = d_major / 2
    ry = d_minor / 2

    y, x = np.ogrid[:v, :h]

    image0 = scale * np.exp(
        -2 * (x - xc_px) ** 2 / rx**2
        - 2 * (y - yc_px) ** 2 / ry**2
    )

    image1 = rotate_image(image0, xc_px, yc_px, phi)

    if noise > 0:
        generator = (
            rng
            if isinstance(rng, np.random.Generator)
            else np.random.default_rng(rng)
        )

        if ntype == "poisson":
            image1 += generator.poisson(noise, size=(v, h))

        elif ntype == "constant":
            image1 += noise

        elif ntype in ("gaussian", "normal"):
            image1 += generator.normal(
                noise, np.sqrt(noise), size=(v, h)
            )

        elif ntype in ("flat", "uniform"):
            image1 += generator.uniform(0, noise, size=(v, h))

        np.place(image1, image1 > max_value, max_value)
        np.place(image1, image1 < 0, 0)

    if max_value < 2**8:
        return image1.astype(np.uint8)
    return image1.astype(np.uint16)


def crop_image_to_rect(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[np.ndarray | None, float | None, float | None]:
    """Crop to a rectangle, padding out-of-bounds regions with a mask."""

    v, h = image.shape

    xmin_req = int(xmin)
    xmax_req = int(xmax)
    ymin_req = int(ymin)
    ymax_req = int(ymax)

    crop_height = ymax_req - ymin_req
    crop_width = xmax_req - xmin_req

    if crop_height < 3 or crop_width < 3:
        return None, None, None

    xmin_valid = max(0, xmin_req)
    xmax_valid = min(h, xmax_req)
    ymin_valid = max(0, ymin_req)
    ymax_valid = min(v, ymax_req)

    if xmin_valid >= xmax_valid or ymin_valid >= ymax_valid:
        return None, None, None

    cropped = image[ymin_valid:ymax_valid, xmin_valid:xmax_valid]

    mask = np.zeros((crop_height, crop_width), dtype=bool)

    if xmin_req < 0 or xmax_req > h or ymin_req < 0 or ymax_req > v:
        padded = np.zeros((crop_height, crop_width), dtype=image.dtype)

        pad_ymin = max(0, -ymin_req)
        pad_xmin = max(0, -xmin_req)
        pad_ymax = pad_ymin + (ymax_valid - ymin_valid)
        pad_xmax = pad_xmin + (xmax_valid - xmin_valid)

        padded[pad_ymin:pad_ymax, pad_xmin:pad_xmax] = cropped

        mask[:, :] = True
        mask[pad_ymin:pad_ymax, pad_xmin:pad_xmax] = False

        cropped = ma.masked_array(padded, mask=mask)

    new_xc = xc_px - xmin_req
    new_yc = yc_px - ymin_req

    return cropped, new_xc, new_yc


def crop_image_to_integration_rect(
    image: np.ndarray,
    xc_px: float,
    yc_px: float,
    d_major: float,
    d_minor: float | None,
    phi: float,
    mask_diameters: float = 3,
) -> tuple[np.ndarray, float, float]:
    """Crop to the rotated integration rectangle around a beam."""

    if d_minor is None:
        return image, xc_px, yc_px
    rect_major = mask_diameters * d_major
    rect_minor = mask_diameters * d_minor
    xp, yp = rotated_rect_arrays(
        xc_px, yc_px, rect_major, rect_minor, phi
    )
    cropped, new_xc, new_yc = crop_image_to_rect(
        image,
        xc_px,
        yc_px,
        min(xp),
        max(xp),
        min(yp),
        max(yp),
    )
    if cropped is None or new_xc is None or new_yc is None:
        raise ValueError(
            "crop_image_to_integration_rect: resulting crop is too small "
            "(d_major=%.1f, d_minor=%.1f px, mask_diameters=%d)"
            % (d_major, d_minor, mask_diameters)
        )
    return cropped, new_xc, new_yc


def create_cmap(
    vmin: float, vmax: float, band_percentage: float = 4
) -> LinearSegmentedColormap:
    """Create a blue-white-red colormap for a signed range."""

    r = vmin / (vmin - vmax)
    delta = band_percentage / 100
    colors = [
        (0, 0, 0.6),
        (0, 0, 1),
        (1, 1, 1),
        (1, 0, 0),
        (0.6, 0, 0),
    ]
    positions = [0, (1 - delta) * r, r, (1 + delta) * r, 1]
    return LinearSegmentedColormap.from_list(
        "plus_minus", list(zip(positions, colors)), N=255
    )


def create_plus_minus_cmap(
    data: npt.NDArray[np.floating],
) -> matplotlib.colors.Colormap:
    """Create reds, blues, or a signed blue-white-red colormap."""

    vmax = float(np.max(data))
    vmin = float(np.min(data))

    if 0 <= vmin <= vmax:
        return plt.get_cmap("Reds")
    if vmin <= vmax <= 0:
        return plt.get_cmap("Blues")

    return create_cmap(vmin, vmax)
