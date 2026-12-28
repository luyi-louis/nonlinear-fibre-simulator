"""Literal CPU port of Cornell MMTools' SRSK tensor preparation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


_ELLIPTICITY_IDENTIFIER = "calc_SRSK:ellipticityError"
_ELLIPTICITY_MESSAGE = (
    "The scalar mode supports only linear and circular polarizations."
)


class _EllipticityError(ValueError):
    identifier = _ELLIPTICITY_IDENTIFIER


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise TypeError(f'"{name}" must be a structure mapping')
    return value


def _scalar(value, name):
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f'"{name}" must contain exactly one scalar')
    return array.reshape(-1)[0]


def _mode_count(value):
    scalar = _scalar(value, "num_spatial_modes")
    if np.iscomplexobj(scalar):
        if scalar.imag != 0:
            raise ValueError("num_spatial_modes must be a real integer")
        scalar = scalar.real
    if not np.isfinite(scalar) or scalar < 0 or scalar != np.floor(scalar):
        raise ValueError("num_spatial_modes must be a nonnegative integer")
    return int(scalar)


def _initial_mode_info(SR, mode_count):
    expected_shape = (mode_count,) * 4
    if SR.shape != expected_shape:
        raise ValueError(
            f"fiber.SR must have shape {expected_shape}, got {SR.shape}"
        )

    coordinates = np.argwhere(SR != 0)
    indices = (coordinates.T + 1).astype(np.uint8, copy=False)
    if coordinates.size:
        values = SR[tuple(coordinates.T)].reshape(-1, 1)
    else:
        values = np.empty((0, 1), dtype=SR.dtype)

    # Octave's ``find`` retains NaNs above, while its ``any`` treats a NaN as
    # false.  Keep that seemingly inconsistent historical distinction here.
    nonzero_34 = np.any((SR != 0) & ~np.isnan(SR), axis=(0, 1))
    linear = np.flatnonzero(nonzero_34.reshape(-1, order="F"))
    if linear.size:
        midx3, midx4 = np.unravel_index(
            linear, nonzero_34.shape, order="F"
        )
        indices_34 = np.vstack((midx3 + 1, midx4 + 1)).astype(np.uint8)
    else:
        indices_34 = np.empty((2, 0), dtype=np.uint8)

    return {
        "nonzero_midx1234s": indices.copy(),
        "SRa": values.copy(),
        "nonzero_midx34s": indices_34.copy(),
    }


def _beginning_idx(indices, mode_count):
    beginning = np.zeros((mode_count, mode_count), dtype=np.uint32)
    ending = np.zeros((mode_count, mode_count), dtype=np.uint32)
    length = indices.shape[1]
    for midx1 in range(1, mode_count + 1):
        matching_first = np.flatnonzero(indices[0] == midx1)
        if not matching_first.size:
            continue
        beginning_midx1 = int(matching_first[0])
        for midx2 in range(1, mode_count + 1):
            matching_second = np.flatnonzero(
                indices[1, beginning_midx1:] == midx2
            )
            if not matching_second.size:
                continue
            position = beginning_midx1 + int(matching_second[0])
            if indices[0, position] != midx1:
                continue
            beginning[midx1 - 1, midx2 - 1] = position + 1
            if midx1 == mode_count and midx2 == mode_count:
                ending[midx1 - 1, midx2 - 1] = length + 1
            else:
                different = np.flatnonzero(indices[1, position:] != midx2)
                if not different.size:
                    raise ValueError(
                        "native beginning_idx produced an empty ending index"
                    )
                ending[midx1 - 1, midx2 - 1] = (
                    position + int(different[0]) + 1
                )
    return beginning.T.copy(), ending.T.copy()


def _refine_cpu(indices, values, mode_count):
    beginning, ending = _beginning_idx(indices, mode_count)
    return indices.copy(), values.copy(), beginning, ending


def _sort_order(indices):
    if indices.shape[1] == 0:
        return np.empty(0, dtype=int)
    return np.lexsort(tuple(indices[::-1]))


def _sort_indices_and_values(indices, values):
    order = _sort_order(indices)
    sorted_indices = indices[:, order].copy()
    flat_values = np.asarray(values).reshape(-1, order="F")
    return sorted_indices, flat_values[order].reshape(-1, 1).copy()


def _sort_indices(indices):
    return indices[:, _sort_order(indices)].copy()


def _calculation_dtype(values):
    dtype = np.asarray(values).dtype
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return dtype
    return np.result_type(dtype, np.float64)


def _factor_array(factors, values):
    value_dtype = _calculation_dtype(values)
    if np.iscomplexobj(factors):
        target = (
            np.complex64
            if value_dtype in (np.dtype(np.float32), np.dtype(np.complex64))
            else np.complex128
        )
    else:
        target = value_dtype
    return np.asarray(factors, dtype=target)


def _octave_real_if_possible(value):
    """Mirror Octave's scalar collapse when a complex result has zero imag."""

    array = np.asarray(value)
    if np.iscomplexobj(array) and array.size == 1 and array.imag.item() == 0:
        return np.asarray(array.real.item(), dtype=array.real.dtype)
    return array


def _octave_multiply(left, right):
    """Multiply real/complex operands without NumPy's spurious 0*Inf term."""

    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if np.iscomplexobj(left_array) and np.iscomplexobj(right_array):
        result = np.asarray(np.multiply(left_array, right_array)).copy()
        left_array, right_array = np.broadcast_arrays(
            left_array, right_array
        )
        any_infinite = (
            np.isinf(left_array.real)
            | np.isinf(left_array.imag)
            | np.isinf(right_array.real)
            | np.isinf(right_array.imag)
        )
        recover = (
            np.isnan(result.real) & np.isnan(result.imag) & any_infinite
        )
        if np.any(recover):
            left_has_infinite = (
                np.isinf(left_array.real) | np.isinf(left_array.imag)
            )
            right_has_infinite = (
                np.isinf(right_array.real) | np.isinf(right_array.imag)
            )

            def normalized(real, imaginary, has_infinite):
                zero_real = np.copysign(np.zeros_like(real), real)
                zero_imaginary = np.copysign(
                    np.zeros_like(imaginary), imaginary
                )
                normalized_real = np.where(
                    np.isinf(real), np.copysign(1, real), zero_real
                )
                normalized_imaginary = np.where(
                    np.isinf(imaginary),
                    np.copysign(1, imaginary),
                    zero_imaginary,
                )
                return (
                    np.where(
                        has_infinite,
                        normalized_real,
                        np.where(np.isnan(real), zero_real, real),
                    ),
                    np.where(
                        has_infinite,
                        normalized_imaginary,
                        np.where(
                            np.isnan(imaginary), zero_imaginary, imaginary
                        ),
                    ),
                )

            a, b = normalized(
                left_array.real, left_array.imag, left_has_infinite
            )
            c, d = normalized(
                right_array.real, right_array.imag, right_has_infinite
            )
            infinity = np.asarray(np.inf, dtype=result.real.dtype)
            with np.errstate(all="ignore"):
                recovered_real = infinity * (a * c - b * d)
                recovered_imaginary = infinity * (a * d + b * c)
            result.real[...] = np.where(
                recover, recovered_real, result.real
            )
            result.imag[...] = np.where(
                recover, recovered_imaginary, result.imag
            )
        return result
    if not np.iscomplexobj(left_array) and not np.iscomplexobj(right_array):
        return np.multiply(left_array, right_array)
    complex_array, real_array = (
        (left_array, right_array)
        if np.iscomplexobj(left_array)
        else (right_array, left_array)
    )
    dtype = np.result_type(complex_array.dtype, real_array.dtype)
    real_part = np.multiply(complex_array.real, real_array)
    imaginary_part = np.multiply(complex_array.imag, real_array)
    result = np.empty(
        np.broadcast_shapes(real_part.shape, imaginary_part.shape),
        dtype=dtype,
    )
    result.real = real_part
    result.imag = imaginary_part
    return result


def _block_values(values, factors):
    factors = _factor_array(factors, values)
    with np.errstate(all="ignore"):
        expanded = _octave_multiply(
            np.asarray(values), factors.reshape(1, -1)
        )
    return expanded.reshape(-1, 1, order="F")


def _blocks(odd, even, patterns):
    choices = []
    for pattern in patterns:
        choices.append(
            np.vstack(
                tuple(even[row] if bit else odd[row] for row, bit in enumerate(pattern))
            )
        )
    if not choices:
        return np.empty((4, 0), dtype=np.uint8)
    return np.concatenate(choices, axis=1).astype(np.uint8, copy=False)


def _polarized(mode_info, ellipticity, spatial_mode_count):
    values = np.asarray(mode_info["SRa"])
    indices = mode_info["nonzero_midx1234s"].astype(np.int64)
    odd = 2 * indices - 1
    even = 2 * indices
    mode_count = spatial_mode_count * 2

    sra_patterns = (
        (0, 0, 0, 0),
        (0, 0, 1, 1),
        (1, 1, 0, 0),
        (1, 1, 1, 1),
    )
    sra_indices = _blocks(odd, even, sra_patterns)
    sra_values = np.tile(values, (4, 1))
    sra_indices, sra_values = _sort_indices_and_values(
        sra_indices, sra_values
    )
    sra_indices, sra_values, sra_begin, sra_end = _refine_cpu(
        sra_indices, sra_values, mode_count
    )
    sra_info = {
        "nonzero_midx1234s": sra_indices,
        "SRa": sra_values,
        "nonzero_midx34s": mode_info["nonzero_midx34s"].copy(),
        "beginning_nonzero": sra_begin,
        "ending_nonzero": sra_end,
    }

    if ellipticity == 0:
        sk_patterns = (
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (0, 0, 1, 1),
            (1, 1, 0, 0),
            (0, 1, 1, 0),
            (1, 0, 0, 1),
        )
        sk_factors = (1, 1, 2 / 3, 2 / 3, 1 / 3, 1 / 3)
        srb_patterns = (
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (0, 1, 0, 1),
            (1, 0, 0, 1),
            (0, 1, 1, 0),
            (1, 0, 1, 0),
        )
        srb_factors = (1, 1, 1 / 2, 1 / 2, 1 / 2, 1 / 2)
    elif ellipticity == 1:
        sk_patterns = (
            (0, 0, 0, 0),
            (0, 0, 1, 1),
            (0, 1, 0, 1),
            (1, 0, 1, 0),
            (1, 1, 0, 0),
            (1, 1, 1, 1),
        )
        sk_factors = (2 / 3, 1, 1 / 3, 1 / 3, 1, 2 / 3)
        srb_patterns = sk_patterns
        srb_factors = (1 / 2, 1 / 2, 1, 1, 1 / 2, 1 / 2)
    else:
        value_dtype = _calculation_dtype(values)
        if np.iscomplexobj(ellipticity):
            factor_dtype = (
                np.complex64
                if value_dtype
                in (np.dtype(np.float32), np.dtype(np.complex64))
                and np.asarray(ellipticity).dtype == np.dtype(np.complex64)
                else np.complex128
            )
        else:
            factor_dtype = value_dtype
        r = np.asarray(ellipticity, dtype=factor_dtype)
        real_dtype = r.real.dtype
        one = np.asarray(1, dtype=real_dtype)
        two = np.asarray(2, dtype=real_dtype)
        with np.errstate(all="ignore"):
            r_squared = _octave_real_if_possible(_octave_multiply(r, r))
            denominator = _octave_real_if_possible(
                np.add(one, r_squared)
            )
            oo = _octave_real_if_possible(
                np.divide(
                    _octave_real_if_possible(np.subtract(one, r_squared)),
                    denominator,
                )
            )
            ee = _octave_real_if_possible(-oo)
            oe = _octave_real_if_possible(
                np.divide(
                    _octave_real_if_possible(_octave_multiply(two, r)),
                    denominator,
                )
            )
        sk_patterns = (
            (0, 0, 0, 0),
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 1, 0, 0),
            (1, 0, 0, 0),
            (0, 0, 1, 1),
            (0, 1, 0, 1),
            (1, 0, 0, 1),
            (0, 1, 1, 0),
            (1, 0, 1, 0),
            (1, 1, 0, 0),
            (0, 1, 1, 1),
            (1, 0, 1, 1),
            (1, 1, 0, 1),
            (1, 1, 1, 0),
            (1, 1, 1, 1),
        )
        oo_squared = _octave_real_if_possible(_octave_multiply(oo, oo))
        oo_oe = _octave_real_if_possible(_octave_multiply(oo, oe))
        oe_squared = _octave_real_if_possible(_octave_multiply(oe, oe))
        oo_ee = _octave_real_if_possible(_octave_multiply(oo, ee))
        ee_oe = _octave_real_if_possible(_octave_multiply(ee, oe))
        ee_squared = _octave_real_if_possible(_octave_multiply(ee, ee))
        sk_term = np.asarray(
            (
                oo_squared,
                oo_oe,
                oo_oe,
                oo_oe,
                oo_oe,
                oe_squared,
                oe_squared,
                oo_ee,
                oo_ee,
                oe_squared,
                oe_squared,
                ee_oe,
                ee_oe,
                ee_oe,
                ee_oe,
                ee_squared,
            ),
            dtype=factor_dtype,
        )
        sra_term = np.asarray(
            (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
            dtype=real_dtype,
        )
        two_thirds = np.asarray(2 / 3, dtype=real_dtype)
        one_third = np.asarray(1 / 3, dtype=real_dtype)
        sk_factors = np.add(
            _octave_multiply(two_thirds, sra_term),
            _octave_multiply(one_third, sk_term),
        )
        srb_patterns = sk_patterns
        srb_term = np.asarray(
            (1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1),
            dtype=real_dtype,
        )
        half = np.asarray(1 / 2, dtype=real_dtype)
        srb_factors = _octave_multiply(half, np.add(srb_term, sk_term))

    sk_indices = _blocks(odd, even, sk_patterns)
    sk_values = _block_values(values, sk_factors)
    sk_indices, sk_values = _sort_indices_and_values(sk_indices, sk_values)
    sk_indices, sk_values, sk_begin, sk_end = _refine_cpu(
        sk_indices, sk_values, mode_count
    )
    sk_info = {
        "nonzero_midx1234s": sk_indices,
        "SK": sk_values,
        "beginning_nonzero": sk_begin,
        "ending_nonzero": sk_end,
    }

    srb_indices = _blocks(odd, even, srb_patterns)
    srb_values = _block_values(values, srb_factors)
    srb_indices, srb_values = _sort_indices_and_values(
        srb_indices, srb_values
    )
    srb_indices, srb_values, srb_begin, srb_end = _refine_cpu(
        srb_indices, srb_values, mode_count
    )
    srb_info = {
        "nonzero_midx1234s": srb_indices,
        "SRb": srb_values,
        "beginning_nonzero": srb_begin,
        "ending_nonzero": srb_end,
    }

    odd_34 = odd[2:4]
    even_34 = even[2:4]
    sra_info["nonzero_midx34s"] = _sort_indices(
        np.concatenate((odd_34, even_34), axis=1).astype(np.uint8)
    )
    srb_pairs = np.concatenate(
        (
            odd_34,
            even_34,
            np.vstack((odd[2], even[3])),
            np.vstack((even[2], odd[3])),
        ),
        axis=1,
    ).astype(np.uint8)
    srb_info["nonzero_midx34s"] = _sort_indices(srb_pairs)
    return sk_info, sra_info, srb_info


def _scaled_copy(values, factor):
    dtype = _calculation_dtype(values)
    factor = np.asarray(factor, dtype=dtype)
    with np.errstate(all="ignore"):
        return np.asarray(_octave_multiply(factor, values)).copy()


def calc_SRSK(fiber, sim, num_spatial_modes):
    """Prepare Cornell's sparse Kerr and Raman overlap tables on the CPU."""

    fiber = _mapping(fiber, "fiber")
    sim = _mapping(sim, "sim")
    mode_count = _mode_count(num_spatial_modes)
    SR = np.asarray(fiber["SR"])
    mode_info = _initial_mode_info(SR, mode_count)

    if bool(_scalar(sim["gpu_yes"], "gpu_yes")):
        raise NotImplementedError(
            "Cornell calc_SRSK GPU arrays are outside the CPU profile"
        )

    if bool(_scalar(sim["scalar"], "scalar")):
        indices, values, beginning, ending = _refine_cpu(
            mode_info["nonzero_midx1234s"],
            mode_info["SRa"],
            mode_count,
        )
        mode_info["nonzero_midx1234s"] = indices
        mode_info["SRa"] = values
        mode_info["beginning_nonzero"] = beginning
        mode_info["ending_nonzero"] = ending
        ellipticity = _scalar(sim["ellipticity"], "ellipticity")
        if ellipticity == 0:
            factor = 1
        elif ellipticity == 1:
            factor = 2 / 3
        else:
            raise _EllipticityError(_ELLIPTICITY_MESSAGE)
        sk_info = {
            "SK": _scaled_copy(mode_info["SRa"], factor),
            "nonzero_midx1234s": mode_info[
                "nonzero_midx1234s"
            ].copy(),
            "beginning_nonzero": mode_info["beginning_nonzero"].copy(),
            "ending_nonzero": mode_info["ending_nonzero"].copy(),
        }
        sra_info = {key: value.copy() for key, value in mode_info.items()}
        srb_info = {
            "SRb": np.array([[0.0]]),
            "nonzero_midx1234s": np.zeros((4, 1), dtype=np.uint8),
            "beginning_nonzero": np.array([[0]], dtype=np.uint32),
            "ending_nonzero": np.array([[0]], dtype=np.uint32),
        }
    else:
        ellipticity = _scalar(sim["ellipticity"], "ellipticity")
        sk_info, sra_info, srb_info = _polarized(
            mode_info, ellipticity, mode_count
        )

    if bool(_scalar(sim["include_Raman"], "include_Raman")):
        fr = _scalar(fiber["fr"], "fr")
        dtype = _calculation_dtype(sk_info["SK"])
        one = np.asarray(1, dtype=dtype)
        sk_info["SK"] = _scaled_copy(sk_info["SK"], one - fr)

    return sk_info, sra_info, srb_info


__all__ = ["calc_SRSK"]
