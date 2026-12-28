"""Faithful CPU port of Cornell's temporal parabolic fit."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import linalg

from .diagnostics import calc_RMS


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _first_nonsingleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1), 0
    )


def _matlab_max(values):
    array = _matlab_array(values)
    if array.size == 0:
        return array.copy()
    return np.fmax.reduce(
        array, axis=_first_nonsingleton_axis(array), keepdims=True
    )


def _matlab_sum(values):
    array = _matlab_array(values)
    return np.sum(
        array, axis=_first_nonsingleton_axis(array), keepdims=True
    )


def _matlab_length(values):
    array = _matlab_array(values)
    return 0 if array.size == 0 else max(array.shape)


def _linear_slice(values, first, last):
    array = _matlab_array(values)
    flat = array.reshape(-1, order="F")[first - 1 : last]
    is_vector = array.ndim == 2 and 1 in array.shape
    if is_vector and array.shape[0] != 1:
        return flat.reshape(-1, 1)
    return flat.reshape(1, -1)


def _sample_std(values):
    array = np.asarray(values)
    if array.size == 0:
        return np.array(np.nan, dtype=array.dtype)
    if array.size == 1:
        return np.array(0, dtype=array.dtype)
    return np.std(array, ddof=1)


def _octave_polyfit(x, y, degree=2):
    x_array = _matlab_array(x)
    y_array = _matlab_array(y)
    y_is_row = y_array.ndim == 2 and y_array.shape[0] == 1
    x_vector = x_array.reshape(-1, order="F")
    y_vector = y_array.reshape(-1, order="F")
    if x_vector.size != y_vector.size:
        raise ValueError("polyfit: X and Y must have the same number of points")

    dtype = np.result_type(x_vector.dtype, y_vector.dtype)
    if dtype.kind not in "fc":
        dtype = np.dtype(np.float64)
    x_vector = x_vector.astype(dtype, copy=False)
    y_vector = y_vector.astype(dtype, copy=False)
    if x_vector.size:
        mean = np.mean(x_vector)
    else:
        mean = np.array(np.nan, dtype=dtype)
    scale = _sample_std(x_vector)
    with np.errstate(all="ignore"):
        normalized = (x_vector - mean) / scale

    powers = np.arange(degree, -1, -1)
    X = (normalized[:, np.newaxis] ** powers[np.newaxis, :]).astype(
        dtype, copy=False
    )
    polymask = np.ones(degree + 1, dtype=bool)
    effective_degree = degree
    padded = False
    point_count = x_vector.size
    if effective_degree >= point_count:
        warnings.warn(
            "polyfit: degree of polynomial N is >= number of data points; "
            "solution is not unique",
            RuntimeWarning,
        )
        effective_degree = point_count
        padded = True
        polymask[:] = False
        if effective_degree:
            polymask[-effective_degree:] = True
    vander = X[:, polymask]

    if vander.shape[1] == 0:
        R = np.empty((0, 0), dtype=dtype)
        coefficients_selected = np.empty((0,), dtype=dtype)
        covariance = np.empty((0, 0), dtype=dtype)
        fitted = np.empty((point_count,), dtype=dtype)
    elif np.any(~np.isfinite(vander)):
        width = vander.shape[1]
        R = np.triu(np.full((width, width), np.nan, dtype=dtype))
        coefficients_selected = np.full(width, np.nan, dtype=dtype)
        covariance = np.full((width, width), np.nan, dtype=dtype)
        fitted = np.full(point_count, np.nan, dtype=dtype)
        warnings.warn("matrix singular to machine precision", RuntimeWarning)
    else:
        Q, R, pivot = linalg.qr(
            vander, mode="economic", pivoting=True, check_finite=False
        )
        right_hand_side = Q.conj().T @ y_vector
        try:
            permuted = linalg.solve_triangular(
                R, right_hand_side, check_finite=False
            )
        except linalg.LinAlgError:
            permuted = np.full(R.shape[1], np.nan, dtype=dtype)
            warnings.warn("matrix singular to machine precision", RuntimeWarning)
        coefficients_selected = np.empty_like(permuted)
        coefficients_selected[pivot] = permuted
        fitted = vander @ coefficients_selected
        try:
            gram = R.conj().T @ R
            factor = linalg.cho_factor(gram, lower=False, check_finite=False)
            base_covariance = linalg.cho_solve(
                factor, np.eye(gram.shape[0], dtype=dtype), check_finite=False
            )
            covariance = base_covariance[np.ix_(pivot, pivot)]
        except (linalg.LinAlgError, ValueError):
            covariance = np.full(R.shape, np.nan, dtype=dtype)

    if y_is_row:
        yf = fitted.reshape(1, -1)
    else:
        yf = fitted.reshape(-1, 1)
    X_output = X.copy()
    if padded:
        X_output[:, ~polymask] = 0
        R_output = np.zeros((R.shape[0], degree + 1), dtype=dtype)
        R_output[:, polymask] = R
        C_output = np.zeros(
            (covariance.shape[0], degree + 1), dtype=dtype
        )
        C_output[:, polymask] = covariance
        coefficients = np.zeros(degree + 1, dtype=dtype)
        coefficients[polymask] = coefficients_selected
    else:
        R_output = R
        C_output = covariance
        coefficients = coefficients_selected
    degrees_freedom = max(0, point_count - effective_degree - 1)
    residual_norm = np.linalg.norm(fitted - y_vector)
    structure = {
        "yf": yf,
        "X": X_output,
        "R": R_output,
        "C": C_output,
        "df": np.asarray(degrees_freedom, dtype=np.float64).reshape(1, 1),
        "normr": np.asarray(residual_norm, dtype=dtype).reshape(1, 1),
    }
    return coefficients.reshape(1, -1), structure, np.asarray(
        [mean, scale], dtype=dtype
    ).reshape(1, 2)


def _octave_polyval(coefficients, x, structure, mu, *, prediction=False):
    values = _matlab_array(x)
    dtype = np.result_type(coefficients.dtype, values.dtype)
    with np.errstate(all="ignore"):
        normalized = (values.astype(dtype) - mu[0, 0]) / mu[0, 1]
        result = np.full(values.shape, coefficients[0, 0], dtype=dtype)
        for coefficient in coefficients.reshape(-1)[1:]:
            result = result * normalized + coefficient
    if not prediction:
        return result, None
    if values.size == 0:
        raise UnboundLocalError("'dy' undefined near line 49, column 14")
    if np.any(~np.isfinite(structure["R"])):
        warnings.warn("matrix singular to machine precision", RuntimeWarning)
    degrees = coefficients.size - 1
    A = normalized.reshape(-1, order="F")[:, np.newaxis] ** np.arange(
        degrees, -1, -1
    )
    with np.errstate(all="ignore"):
        if structure["R"].shape[0] == structure["R"].shape[1]:
            divided = linalg.solve_triangular(
                structure["R"].T, A.T, check_finite=False
            ).T
            delta = (
                np.sqrt(1 + np.sum(np.abs(divided) ** 2, axis=1))
                * structure["normr"].item()
                / np.sqrt(structure["df"].item())
            )
        else:
            delta = np.full(values.size, np.nan, dtype=dtype)
    return result, delta.reshape(values.shape, order="F")


def _plot_fit(time, intensity, fitted_profile):
    import matplotlib.pyplot as plt

    intensity = np.asarray(intensity) / np.max(intensity)
    fitted_profile = np.asarray(fitted_profile) / np.max(fitted_profile)
    x = np.asarray(time).reshape(-1, order="F")
    y_intensity = intensity.reshape(-1, order="F")
    y_fitted = fitted_profile.reshape(-1, order="F")
    figure = plt.figure()
    axes = figure.add_subplot(1, 1, 1)
    axes.plot(x, y_intensity, "b", linewidth=2)
    axes.plot(x, y_fitted, "r", linewidth=2)
    axes.set_ylim(0, np.max(y_intensity) * 1.5)
    axes.set_ylabel("Power (norm.)")
    axes.set_xlim(x[0], x[-1])
    axes.set_xlabel("Time (ps)")
    axes.legend(("Temporal profile", "Fitted profile"))
    axes.tick_params(labelsize=14)


def fit_parabola(t, At, *optional):
    """Fit Cornell's thresholded temporal intensity to a quadratic."""

    if len(optional) > 1:
        raise ValueError("It takes only at most 1 optional input")
    verbose = True if not optional else optional[0]
    input_time = _matlab_array(t)
    field = _matlab_array(At)
    intensity = np.abs(field) ** 2
    with np.errstate(all="ignore"):
        intensity[intensity < _matlab_max(intensity) / 20] = 0
        duration, center_time = calc_RMS(input_time, intensity)
        duration = duration * 2
        distance = np.abs(input_time - center_time)
        center_index = np.argmin(
            distance, axis=_first_nonsingleton_axis(distance), keepdims=True
        ) + 1
        point_count = _matlab_length(input_time)
        step = (
            input_time.reshape(-1, order="F")[-1]
            - input_time.reshape(-1, order="F")[0]
        ) / (point_count - 1)
        duration_index = np.ceil(duration / step)
        span_index = np.ceil(duration_index * 1.5)
        left_values = np.fmax(1, center_index - span_index)
        right_values = np.fmin(point_count, center_index + span_index)
        if left_values.size > 1:
            for _ in range(2):
                warnings.warn("colon arguments should be scalars", RuntimeWarning)
        left = int(left_values.reshape(-1, order="F")[0])
        right = int(right_values.reshape(-1, order="F")[0])

    time_window = _linear_slice(input_time, left, right)
    intensity_window = _linear_slice(intensity, left, right)
    window_count = _matlab_length(time_window)
    left_duration = int(np.fmax(
        1,
        np.ceil(window_count / 2) - np.floor(duration_index.flat[0] * 0.7),
    ))
    right_duration = int(np.fmin(
        window_count,
        np.ceil(window_count / 2) + np.floor(duration_index.flat[0] * 0.7),
    ))
    positive = np.flatnonzero(
        (intensity_window > intensity_window / 2).reshape(-1, order="F")
    )
    if positive.size:
        left_duration = max(left_duration, int(positive[0]) + 1)
        right_duration = min(right_duration, int(positive[-1]) + 1)
    elif left_values.size > 1:
        # Row inputs give a row of durations, which max() cannot pair with [].
        raise ValueError("max: nonconformant arguments")
    else:
        left_duration, right_duration = 1, 0
    if left_values.size > 1:
        warnings.warn("colon arguments should be scalars", RuntimeWarning)
    fitting_time = _linear_slice(time_window, left_duration, right_duration)
    fitting_intensity = _linear_slice(
        intensity_window, left_duration, right_duration
    )

    coefficients, structure, mu = _octave_polyfit(
        fitting_time, fitting_intensity, 2
    )
    fitted_window, _ = _octave_polyval(
        coefficients, time_window, structure, mu, prediction=True
    )
    fitted_window[fitted_window < 0] = 0
    with np.errstate(all="ignore"):
        residual = (intensity_window - fitted_window) ** 2
        deviation = np.emath.sqrt(
            _matlab_sum(residual) / _matlab_sum(intensity_window**2)
        )

    if bool(np.asarray(verbose).item()):
        original_intensity = np.abs(field) ** 2
        original_window = _linear_slice(original_intensity, left, right)
        _plot_fit(time_window, original_window, fitted_window)

    fitted_profile, _ = _octave_polyval(
        coefficients, input_time, structure, mu, prediction=True
    )
    fitted_profile[fitted_profile < 0] = 0
    return fitted_profile, deviation, (coefficients, structure, mu)


__all__ = ["fit_parabola"]
