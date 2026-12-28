"""Faithful CPU port of Cornell's narrowband scaled Fourier transform."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from .fibre_building import _linspace


def _scalar(value):
    return np.asarray(value).item()


def _first_non_singleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1),
        0,
    )


def _ordered_sum(values):
    """Sum the first axis in order, as Octave does; np.sum adds by blocks.

    The pulse centre is multiplied by the scale and by the sample number, so
    one lost bit there shows in the recovered field.
    """

    if not values.shape[0]:
        return np.zeros(values.shape[1:], dtype=values.dtype)
    return np.cumsum(values, axis=0)[-1]


def _average_center_single(field):
    point_count = field.shape[0]
    weights = np.arange(1, point_count + 1, dtype=np.float64).reshape(
        (point_count,) + (1,) * (field.ndim - 1)
    )
    power = np.abs(field) ** 2
    return (
        _ordered_sum((weights * power).reshape(-1, order="F"))
        / _ordered_sum(power.reshape(-1, order="F"))
    )


def _row_mrdivide(numerator, denominator):
    numerator = np.asarray(numerator).reshape(-1)
    denominator = np.asarray(denominator).reshape(-1)
    if numerator.size == 1 and denominator.size == 1:
        return np.divide(numerator[0], denominator[0])
    return np.sum(numerator * np.conj(denominator)) / np.sum(
        denominator * np.conj(denominator)
    )


def _average_center_recover(field):
    point_count = field.shape[0]
    weights = np.arange(1, point_count + 1, dtype=np.float64).reshape(
        (point_count,) + (1,) * (field.ndim - 1)
    )
    power = np.abs(field) ** 2
    return _row_mrdivide(
        _ordered_sum(weights * power),
        _ordered_sum(power),
    )


def _convert_center(field):
    point_count = field.shape[0]
    power = np.abs(field) ** 2
    summed_power = np.sum(power, axis=1)
    peak_position = int(np.argmax(summed_power, axis=0).reshape(-1)[0]) + 1
    average_center = _average_center_single(field)
    if abs(peak_position - average_center) > point_count / 4:
        shifted = np.fft.fftshift(field, axes=0)
        average_center = _average_center_single(shifted)
        half = np.floor(point_count / 2)
        if average_center >= half + 1:
            average_center = average_center - half
        else:
            average_center = average_center + half
    return average_center


def _recover_center(field):
    point_count = field.shape[0]
    peak_position = np.argmax(np.abs(field) ** 2, axis=0) + 1
    average_center = _average_center_recover(field)
    if np.all(np.abs(peak_position - average_center) > point_count / 4):
        shifted = np.fft.fftshift(field)
        average_center = _average_center_recover(shifted)
        half = np.floor(point_count / 2)
        if average_center >= half + 1:
            average_center = average_center - half
        else:
            average_center = average_center + half
    return average_center


def _phase_shift(point_count, center):
    indices = np.arange(1, point_count + 1, dtype=np.float64).reshape(-1, 1)
    return np.fft.ifftshift(
        2 * np.pi * indices / point_count * center,
        axes=0,
    )


def _octave_colon_indices(point_count, step):
    values = np.arange(1, point_count + 1, step, dtype=np.float64)
    if np.any(values != np.floor(values)):
        warnings.warn("non-integer range used as index", RuntimeWarning)
    return np.floor(values + 0.5).astype(np.int64) - 1


def _linear_interp_extrapolate(values, query):
    array = np.asarray(values)
    point_count = array.shape[0]
    if point_count < 2:
        raise ValueError("interp1: minimum of 2 points required in each dimension")
    query = np.asarray(query, dtype=np.float64)
    lower = np.floor(query).astype(np.int64) - 1
    lower = np.clip(lower, 0, point_count - 2)
    fraction = query - (lower + 1)
    fraction = fraction.reshape(
        fraction.shape + (1,) * (array.ndim - 1)
    )
    return array[lower] + fraction * (array[lower + 1] - array[lower])


@dataclass(frozen=True, slots=True)
class NarrowbandScaledFT:
    """Stateless Python namespace for Cornell's ``convert`` and ``recover``."""

    # A dark column has its centre at 0/0: Octave gives NaN without a word.
    @np.errstate(all="ignore")
    def convert(self, At, cs):
        """Decimate a scalar temporal field with Cornell's scaled transform."""

        field = np.asarray(At)
        factor = _scalar(cs)
        point_count = field.shape[0]
        if factor < 1:
            raise ValueError("cs must be larger than or equal to 1.")
        if np.mod(point_count, factor) != 0:
            raise ValueError(
                "cs must be a divisor of Nt, the number of sampling points "
                "of At."
            )
        if field.size != point_count:
            raise ValueError(
                "Current implementation of narrowband transformation "
                "supports only a single-mode scalar field."
            )

        pulse_center = _convert_center(field)
        phase_shift = _phase_shift(point_count, pulse_center)
        spectrum = np.fft.ifft(field, axis=0)
        phase = np.fft.ifftshift(
            np.unwrap(
                np.angle(
                    np.fft.fftshift(
                        spectrum * np.exp(-1j * phase_shift), axes=0
                    )
                ),
                axis=_first_non_singleton_axis(spectrum),
            ),
            axes=0,
        )
        phase = phase - phase[0:1]

        sample_indices = _octave_colon_indices(point_count, factor)
        transformed_phase = phase[sample_indices] / factor
        if np.any(
            np.arange(1, point_count + 1, factor, dtype=np.float64)
            != np.floor(
                np.arange(1, point_count + 1, factor, dtype=np.float64)
            )
        ):
            warnings.warn("non-integer range used as index", RuntimeWarning)
        transformed_spectrum = (
            np.sqrt(factor)
            * np.abs(spectrum[sample_indices])
            * np.exp(1j * transformed_phase)
        )

        transformed_count = int(point_count / factor)
        transformed_phase_shift = _phase_shift(
            transformed_count, pulse_center / factor
        )
        return np.fft.fft(
            transformed_spectrum * np.exp(1j * transformed_phase_shift),
            axis=0,
        )

    @np.errstate(all="ignore")
    def recover(self, transformed_At, cs):
        """Interpolate a scaled field with Cornell's lossy recovery path."""

        field = np.asarray(transformed_At)
        factor = _scalar(cs)
        point_count = field.shape[0]
        if factor < 1:
            raise ValueError("cs must be larger than or equal to 1.")

        pulse_center = _recover_center(field)
        transformed_phase_shift = _phase_shift(point_count, pulse_center)
        transformed_spectrum = np.fft.ifft(field, axis=0)
        transformed_phase = np.fft.ifftshift(
            np.unwrap(
                np.angle(
                    np.fft.fftshift(
                        transformed_spectrum
                        * np.exp(-1j * transformed_phase_shift),
                        axes=0,
                    )
                ),
                axis=_first_non_singleton_axis(transformed_spectrum),
            ),
            axes=0,
        )
        transformed_phase = transformed_phase - transformed_phase[0:1]

        recovered_count_value = point_count * factor
        recovered_count = int(recovered_count_value)
        if recovered_count != recovered_count_value:
            raise ValueError("conversion of non-integer size to integer failed")
        recover_index = _linspace(1, point_count + 1, recovered_count + 1)[:-1]
        if point_count % 2 == 1:
            rotation = int(np.ceil((factor - 1) / 2))
            if rotation:
                recover_index = np.concatenate(
                    (
                        recover_index[-rotation:] - point_count,
                        recover_index[:-rotation],
                    )
                )

        phase = np.fft.ifftshift(
            _linear_interp_extrapolate(
                np.fft.fftshift(transformed_phase, axes=0),
                recover_index,
            )
            * factor,
            axes=0,
        )
        magnitude = np.fft.ifftshift(
            _linear_interp_extrapolate(
                np.abs(np.fft.fftshift(transformed_spectrum, axes=0)),
                recover_index,
            ),
            axes=0,
        )
        phase_shift = _phase_shift(
            recovered_count, pulse_center * factor
        )
        return np.fft.fft(
            magnitude * np.exp(1j * (phase + phase_shift)) / np.sqrt(factor),
            axis=0,
        )


def narrowband_scaledFT():
    """Return a stateless namespace equivalent to Cornell's handle struct."""

    return NarrowbandScaledFT()


__all__ = ["NarrowbandScaledFT", "narrowband_scaledFT"]
