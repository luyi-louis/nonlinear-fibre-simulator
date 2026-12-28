"""Background helpers faithful to ``laserbeamsize`` 2.5.0."""

import numpy as np
import numpy.typing as npt


__all__ = (
    "corner_mask",
    "perimeter_mask",
    "rotated_rect_mask",
    "elliptical_mask",
    "iso_background_mask",
    "corner_background",
    "iso_background",
    "subtract_background_image",
    "subtract_constant",
    "subtract_corner_background",
    "subtract_iso_background",
    "subtract_tilted_background",
)


def _get_unmasked_bounding_box(
    image: np.ndarray,
) -> tuple[int, int, int, int, int, int] | None:
    v, h = image.shape

    if np.ma.is_masked(image):
        img_mask = np.ma.getmaskarray(image)
        unmasked_rows = np.where(~img_mask.all(axis=1))[0]
        unmasked_cols = np.where(~img_mask.all(axis=0))[0]

        if len(unmasked_rows) == 0 or len(unmasked_cols) == 0:
            return None

        row_min = unmasked_rows[0]
        row_max = unmasked_rows[-1] + 1
        col_min = unmasked_cols[0]
        col_max = unmasked_cols[-1] + 1
        v_inner = row_max - row_min
        h_inner = col_max - col_min
    else:
        row_min, row_max = 0, v
        col_min, col_max = 0, h
        v_inner = v
        h_inner = h

    return row_min, row_max, col_min, col_max, v_inner, h_inner


def _apply_image_mask(
    mask: npt.NDArray[np.bool_], image: np.ndarray
) -> npt.NDArray[np.bool_]:
    if np.ma.is_masked(image):
        return mask & ~np.ma.getmaskarray(image)
    return mask


def _fractional_mask_size(length: int, fraction: float) -> int:
    if fraction <= 0 or length <= 0:
        return 0
    return max(1, int(length * fraction))


def elliptical_mask(
    image: np.ndarray,
    xc: float,
    yc: float,
    d_major: float,
    d_minor: float,
    phi: float,
) -> npt.NDArray[np.bool_]:
    """Create the native rotated elliptical mask."""

    v, h = image.shape
    y, x = np.ogrid[:v, :h]

    sinphi = np.sin(phi)
    cosphi = np.cos(phi)
    rx = d_major / 2
    ry = d_minor / 2
    if rx == 0 or ry == 0:
        raise ValueError(
            "d_major and d_minor must be non-zero for elliptical_mask()"
        )
    xx = x - xc
    yy = y - yc
    r2 = (xx * cosphi - yy * sinphi) ** 2 / rx**2 + (
        xx * sinphi + yy * cosphi
    ) ** 2 / ry**2
    the_mask = r2 <= 1

    return _apply_image_mask(the_mask, image)


def corner_mask(
    image: np.ndarray, corner_fraction: float = 0.035
) -> npt.NDArray[np.bool_]:
    """Create the native four-corner boolean mask."""

    v, h = image.shape
    bbox = _get_unmasked_bounding_box(image)
    if bbox is None:
        return np.full((v, h), False, dtype=bool)

    row_min, row_max, col_min, col_max, v_inner, h_inner = bbox
    n = _fractional_mask_size(v_inner, corner_fraction)
    m = _fractional_mask_size(h_inner, corner_fraction)
    the_mask = np.full((v, h), False, dtype=bool)
    the_mask[row_min : row_min + n, col_min : col_min + m] = True
    the_mask[row_min : row_min + n, col_max - m : col_max] = True
    the_mask[row_max - n : row_max, col_min : col_min + m] = True
    the_mask[row_max - n : row_max, col_max - m : col_max] = True
    return _apply_image_mask(the_mask, image)


def perimeter_mask(
    image: np.ndarray, corner_fraction: float = 0.035
) -> npt.NDArray[np.bool_]:
    """Create the native rectangular perimeter mask."""

    v, h = image.shape
    bbox = _get_unmasked_bounding_box(image)
    if bbox is None:
        return np.full((v, h), False, dtype=bool)

    row_min, row_max, col_min, col_max, v_inner, h_inner = bbox
    n = _fractional_mask_size(v_inner, corner_fraction)
    m = _fractional_mask_size(h_inner, corner_fraction)

    the_mask = np.full((v, h), False, dtype=bool)
    the_mask[row_min:row_max, col_min : col_min + m] = True
    the_mask[row_min:row_max, col_max - m : col_max] = True
    the_mask[row_min : row_min + n, col_min:col_max] = True
    the_mask[row_max - n : row_max, col_min:col_max] = True

    return _apply_image_mask(the_mask, image)


def rotated_rect_mask(
    image: np.ndarray,
    xc: float,
    yc: float,
    d_major: float,
    d_minor: float,
    phi: float,
) -> npt.NDArray[np.bool_]:
    """Create the native inclusive rotated rectangular mask."""

    height, width = image.shape
    rx = d_major / 2
    ry = d_minor / 2

    y, x = np.ogrid[:height, :width]
    x = x - xc
    y = y - yc

    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    x_rot = x * cos_phi + y * sin_phi
    y_rot = -x * sin_phi + y * cos_phi
    mask = (np.abs(x_rot) <= rx) & (np.abs(y_rot) <= ry)
    return _apply_image_mask(mask, image)


def iso_background_mask(
    image: np.ndarray, corner_fraction: float = 0.035, nT: float = 3
) -> npt.NDArray[np.bool_]:
    """Return the native strict-threshold ISO background mask."""

    ave, std = corner_background(
        image, corner_fraction=corner_fraction
    )
    threshold = ave + nT * std
    background_mask = image < threshold
    return _apply_image_mask(background_mask, image)


def subtract_background_image(
    original: np.ndarray, background: np.ndarray
) -> np.ndarray:
    """Subtract a background image after the native ordered validation."""

    if not isinstance(original, np.ndarray) or not isinstance(
        background, np.ndarray
    ):
        raise TypeError(
            'Inputs "original" and "background" must be numpy arrays.'
        )

    if original.ndim != 2 or background.ndim != 2:
        raise ValueError(
            'Inputs "original" and "background" must be two-dimensional arrays.'
        )

    if original.shape != background.shape:
        raise ValueError(
            'Inputs "original" and "background" must have equal shapes.'
        )

    o = original.astype(float)
    b = background.astype(float)
    subtracted = o - b
    return subtracted


def subtract_constant(
    original: np.ndarray, background: float, iso_noise: bool = True
) -> np.ndarray:
    """Subtract a constant with the native optional clipping order."""

    subtracted = original.astype(float)

    if not iso_noise:
        np.place(subtracted, subtracted < background, background)

    subtracted -= background
    return subtracted


def corner_background(
    image: np.ndarray, corner_fraction: float = 0.035
) -> tuple[float, float]:
    """Return the native mean and standard deviation of corner pixels."""

    if corner_fraction == 0:
        return 0, 0
    mask = corner_mask(image, corner_fraction)
    img = np.ma.masked_array(image, ~mask)
    mean = np.mean(img)
    stdev = np.std(img)
    return mean, stdev


def iso_background(
    image: np.ndarray, corner_fraction: float = 0.035, nT: float = 3
) -> tuple[float, float]:
    """Return the native ISO estimate for unilluminated pixels."""

    if corner_fraction < 0 or corner_fraction > 0.25:
        raise ValueError(
            "corner_fraction must be non-negative and less than 0.25."
        )

    if corner_fraction == 0:
        return 0, 0

    ave, std = corner_background(
        image, corner_fraction=corner_fraction
    )
    threshold = ave + nT * std
    unilluminated = image[image <= threshold]

    if len(unilluminated) == 0:
        raise ValueError(
            "est bkgnd=%.2f stdev=%.2f. No values in image are <= %.2f."
            % (ave, std, threshold)
        )

    mean = np.mean(unilluminated)
    stdev = np.std(unilluminated)
    return mean, stdev


def subtract_iso_background(
    image: np.ndarray,
    corner_fraction: float = 0.035,
    nT: float = 3,
    iso_noise: bool = True,
) -> np.ndarray:
    """Return an image with the native ISO background treatment."""

    back, sigma = iso_background(
        image, corner_fraction=corner_fraction, nT=nT
    )

    subtracted = image.astype(float)
    subtracted -= back

    if not iso_noise:
        threshold = nT * sigma
        np.place(subtracted, subtracted < threshold, 0)

    return subtracted


def subtract_corner_background(
    image: np.ndarray,
    corner_fraction: float = 0.035,
    nT: float = 3,
    iso_noise: bool = True,
) -> np.ndarray:
    """Subtract the native corner-estimated background."""

    back, sigma = corner_background(image, corner_fraction)

    subtracted = image.astype(float)
    subtracted -= back

    if not iso_noise:
        threshold = nT * sigma
        np.place(subtracted, subtracted < threshold, 0)

    return subtracted


def subtract_tilted_background(
    image: np.ndarray, corner_fraction: float = 0.035
) -> np.ndarray:
    """Subtract the native plane fitted to the image perimeter."""

    if corner_fraction == 0:
        return image.astype(float)

    v, h = image.shape
    xx, yy = np.meshgrid(range(h), range(v))

    mask = perimeter_mask(image, corner_fraction=corner_fraction)
    perimeter_values = image[mask]
    coords = np.stack(
        (yy[mask], xx[mask], np.ones(np.size(perimeter_values))), 1
    )

    rhs = np.array(perimeter_values).T
    A = np.array(coords)
    a, b, c = np.linalg.inv(A.T @ A) @ A.T @ rhs

    z = a * yy + b * xx + c
    z -= np.std(perimeter_values)

    return subtract_background_image(image, z)
