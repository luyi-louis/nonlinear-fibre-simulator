"""Elementary image moments faithful to ``laserbeamsize`` 2.5.0."""

import numpy as np
import scipy.ndimage

from .background import rotated_rect_mask, subtract_iso_background


__all__ = ("basic_beam_size", "beam_size")


def wrap_phi(phi: float) -> float:
    """Wrap phi to range (-pi/2, pi/2]."""

    phi = phi % np.pi
    if phi > np.pi / 2:
        phi -= np.pi
    return phi


def _rotate_points(x, y, x0, y0, phi):
    xp = x - x0
    yp = y - y0

    s = np.sin(-phi)
    c = np.cos(-phi)

    xf = xp * c - yp * s
    yf = xp * s + yp * c

    xf += x0
    yf += y0
    return xf, yf


def _rotate_image(original, x0, y0, phi):
    if phi is None:
        return original

    cy, cx = (np.array(original.shape) - 1) / 2.0
    rotated = scipy.ndimage.rotate(original, np.degrees(phi), order=1)
    ry, rx = (np.array(rotated.shape) - 1) / 2.0

    new_x0, new_y0 = _rotate_points(x0, y0, cx, cy, phi)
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
    s[sv1:sv1_end, sh1:sh1_end] = rotated[rv1:rv1_end, rh1:rh1_end]
    return s


def basic_beam_size(
    original: np.ndarray, phi_fixed: float | None = None
) -> tuple[float, float, float, float | None, float]:
    """Determine uncorrected ISO 11146 image moments."""

    if np.ma.is_masked(original):
        image = np.ma.filled(original, 0).astype(float)
    else:
        image = original.astype(float)

    v, h = image.shape
    p = np.sum(image, dtype=float)

    if p == 0:
        return int(h / 2), int(v / 2), 0, 0, 0

    hh = np.arange(h, dtype=float)
    vv = np.arange(v, dtype=float)
    xc = np.sum(np.dot(image, hh)) / p
    yc = np.sum(np.dot(image.T, vv)) / p

    if phi_fixed is not None:
        image = _rotate_image(image, xc, yc, -phi_fixed)
        p = np.sum(image, dtype=float)
        xc = np.sum(np.dot(image, hh)) / p
        yc = np.sum(np.dot(image.T, vv)) / p

    hs = hh - xc
    vs = vv - yc
    xx = np.sum(np.dot(image, hs**2)) / p
    yy = np.sum(np.dot(image.T, vs**2)) / p

    xy = 0
    if phi_fixed is None:
        xy = np.dot(np.dot(image.T, vs), hs) / p

    diff = xx - yy
    disc = np.sqrt(diff**2 + 4 * xy**2)
    phi_ = 0.5 * np.arctan2(2 * xy, diff)

    d_major = np.sqrt(max(0, 8 * (xx + yy + disc)))

    if xx + yy - disc > 0:
        d_minor = np.sqrt(8 * (xx + yy - disc))
    else:
        d_minor = None

    if phi_fixed is None:
        phi_ *= -1
        phi_ = wrap_phi(phi_)
    else:
        phi_ = phi_fixed

    return xc, yc, d_major, d_minor, phi_


def _validate_inputs(
    image: np.ndarray,
    mask_diameters: float = 3,
    corner_fraction: float = 0.035,
    nT: float = 3,
    max_iter: int = 25,
    phi_fixed: float | None = None,
) -> None:
    if len(image.shape) > 2:
        raise ValueError("Color images not supported. Image must be 2D.")

    if mask_diameters <= 0 or mask_diameters > 5:
        raise ValueError(
            "mask_diameters must be a positive number less than 5."
        )

    if corner_fraction < 0 or corner_fraction > 0.25:
        raise ValueError(
            "corner_fraction must be a non-negative number less than 0.25."
        )

    if nT < 2 or nT > 4:
        raise ValueError("nT must be between 2 and 4.")

    if max_iter < 0 or not isinstance(max_iter, int):
        raise ValueError("max_iter must be a non-negative integer.")

    if phi_fixed is not None and abs(phi_fixed) > np.pi:
        raise ValueError("the angle phi should be in radians!")


def beam_size(
    image: np.ndarray,
    mask_diameters: float = 3,
    corner_fraction: float = 0.035,
    nT: float = 3,
    max_iter: int = 25,
    phi_fixed: float | None = None,
    iso_noise: bool = True,
) -> tuple[float, float, float, float | None, float]:
    _validate_inputs(
        image, mask_diameters, corner_fraction, nT, max_iter, phi_fixed
    )

    image_no_bkgnd = subtract_iso_background(
        image,
        corner_fraction=corner_fraction,
        nT=nT,
        iso_noise=False,
    )
    xc, yc, d_major, d_minor, phi_ = basic_beam_size(
        image_no_bkgnd, phi_fixed
    )

    if iso_noise:
        image_no_bkgnd = subtract_iso_background(
            image,
            corner_fraction=corner_fraction,
            nT=nT,
            iso_noise=True,
        )

    for _iteration in range(1, max_iter):
        if d_minor is None:
            return xc, yc, d_major, d_minor, phi_
        xc2, yc2, dx2, dy2 = xc, yc, d_major, d_minor

        rect_major = mask_diameters * d_major
        rect_minor = mask_diameters * d_minor
        mask = rotated_rect_mask(
            image, xc, yc, rect_major, rect_minor, -phi_
        )
        masked_image = np.copy(image_no_bkgnd)
        masked_image[~mask] = 0

        if phi_fixed is None:
            xc, yc, d_major, d_minor, phi_ = basic_beam_size(masked_image)
        else:
            xc, yc, d_major, d_minor, phi_ = basic_beam_size(
                masked_image, phi_
            )

        if d_minor is None:
            return xc, yc, d_major, d_minor, phi_

        if (
            abs(xc - xc2) < 1
            and abs(yc - yc2) < 1
            and abs(d_major - dx2) < 1
            and abs(d_minor - dy2) < 1
        ):
            break

    return xc, yc, d_major, d_minor, phi_
