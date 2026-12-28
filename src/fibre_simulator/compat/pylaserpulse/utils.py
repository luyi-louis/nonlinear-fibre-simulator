"""Pure utility lots from the GPL-3.0-or-later ``pyLaserPulse`` snapshot."""

from __future__ import annotations

import math

import numpy as np
import scipy.constants as const
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from . import exceptions


fft = np.fft.fft
ifft = np.fft.ifft
fftshift = np.fft.fftshift
ifftshift = np.fft.ifftshift


arbsmall = 1e-100


def check_dict_keys(key_list, d, param_name):
    if not isinstance(d, dict):
        raise TypeError("%s must be a dictionary." % param_name)
    for item in key_list:
        try:
            d[item]
        except KeyError as err:
            msg = "Dictionary %s must contain key '%s'"
            raise KeyError(msg % (param_name, item)) from err


def find_nearest(search_value, container):
    try:
        container = np.asarray(container)
    except Exception:
        pass
    index = np.argmin(np.abs(container - search_value))
    value = container[index]
    return index, value


def get_width(axis, data, meas_point=0.5):
    points = len(axis)
    half_points = int(points / 2)
    maximum = np.amax(data)
    idx_maximum = np.argmax(data)
    data = np.roll(data, -idx_maximum + half_points)

    idx_1 = find_nearest(meas_point * maximum, data[0:half_points])[0]
    idx_2 = (
        find_nearest(meas_point * maximum, data[half_points::])[0]
        + half_points
    )
    FWHM = np.abs(axis[idx_2] - axis[idx_1])
    return FWHM


def get_FWe2M(axis, data):
    return get_width(axis, data, meas_point=np.exp(-2))


def swap_halves(arr, axis=-1):
    pts = arr.shape[axis]
    half_1 = arr.take(indices=range(0, int(pts / 2)), axis=axis)
    half_2 = arr.take(indices=range(int(pts / 2), pts), axis=axis)
    return np.append(half_2, half_1, axis=axis)


def interpolate_data_from_file(
    filename,
    axis,
    axis_scale,
    data_scale,
    interp_kind="linear",
    fill_value="extrapolate",
    input_log=False,
    return_log=False,
):
    try:
        data = np.loadtxt(filename, delimiter=",", dtype=np.float64)
    except ValueError:
        data = np.loadtxt(filename, delimiter="\t", dtype=np.float64)
    if input_log:
        data[:, 1] = 10 ** (data[:, 1] / 10)
    data[:, 1] = data_scale * data[:, 1]

    sorted_indices = np.argsort(data[:, 0])
    data[:, 0] = axis_scale * data[sorted_indices, 0]
    data[:, 1] = data[sorted_indices, 1]

    data_func = interp1d(
        data[:, 0],
        data[:, 1],
        kind=interp_kind,
        fill_value=fill_value,
        bounds_error=False,
    )
    data = data_func(axis)
    if return_log:
        data = -1 * np.log(10 ** (-1 * data / 10))
    return data


def load_Raman(filename, time_window, dt):
    """Load the native parallel and perpendicular Raman contributions."""

    data = np.loadtxt(filename, delimiter="\t", skiprows=4)
    scaling = np.loadtxt(filename, skiprows=1, max_rows=1)
    time = data[:, 0] * 1e-15
    Raman = data[:, 1:3]
    time_1 = np.linspace(0, np.amax(time), len(time))
    time_2 = np.linspace(0, np.amax(time), int(np.amax(time) / dt))
    interp_Raman = interp1d(
        time_1, Raman, axis=0, kind="cubic"
    )(time_2)
    Raman = np.zeros((len(time_window), 2))
    Raman[0 : len(interp_Raman), :] = interp_Raman
    Raman = (
        fft(Raman / (np.sum(Raman, axis=0)), axis=0)
        * (2 * np.pi) ** 0.5
        / dt
    )

    Raman[:, 1] = (1 / scaling) * Raman[:, 1]
    return Raman


def load_cross_sections(
    filename, delimiter, axis, axis_scale, interp_kind="linear"
):
    """Load the native active-dopant cross-section data."""

    data = np.loadtxt(filename, delimiter=delimiter)
    sorted_indices = np.argsort(data[:, 0])
    data = data[sorted_indices, :]
    data[:, 0] *= axis_scale
    min_wl = data[:, 0].min()
    max_wl = data[:, 0].max()
    absorption_func = interp1d(
        data[:, 0],
        data[:, 2],
        kind=interp_kind,
        fill_value=0,
        bounds_error=False,
    )
    emission_func = interp1d(
        data[:, 0],
        data[:, 1],
        kind=interp_kind,
        fill_value=0,
        bounds_error=False,
    )
    absorption = absorption_func(axis)
    emission = emission_func(axis)

    absorption[absorption <= 0] = arbsmall
    emission[emission <= 0] = arbsmall

    log_abs = np.log(absorption)
    log_ems = np.log(emission)

    log_raw_abs = np.log(data[:, 2])
    log_raw_ems = np.log(data[:, 1])

    dlog_raw_abs_r = np.average(
        np.gradient(log_raw_abs, data[:, 0])[0:19]
    )
    dlog_raw_abs_l = np.average(
        np.gradient(log_raw_abs, data[:, 0])[-21:-1]
    )
    dlog_raw_ems_r = np.average(
        np.gradient(log_raw_ems, data[:, 0])[0:19]
    )
    dlog_raw_ems_l = np.average(
        np.gradient(log_raw_ems, data[:, 0])[-21:-1]
    )

    indices = np.linspace(0, len(axis) - 1, len(axis))
    log_abs_y_l = int(np.amin(indices[absorption > arbsmall]))
    log_abs_y_r = int(np.amax(indices[absorption > arbsmall]))
    log_ems_y_l = int(np.amin(indices[emission > arbsmall]))
    log_ems_y_r = int(np.amax(indices[emission > arbsmall]))

    log_line_abs_l = dlog_raw_abs_l * axis
    log_line_abs_r = dlog_raw_abs_r * axis
    log_line_ems_l = dlog_raw_ems_l * axis
    log_line_ems_r = dlog_raw_ems_r * axis

    log_line_abs_l -= (
        log_line_abs_l[log_abs_y_l] - log_abs[log_abs_y_l]
    )
    log_line_abs_r -= (
        log_line_abs_r[log_abs_y_r] - log_abs[log_abs_y_r]
    )
    log_line_ems_l -= (
        log_line_ems_l[log_ems_y_l] - log_ems[log_ems_y_l]
    )
    log_line_ems_r -= (
        log_line_ems_r[log_ems_y_r] - log_ems[log_ems_y_r]
    )

    log_abs[0:log_abs_y_l] = log_line_abs_l[0:log_abs_y_l]
    log_abs[log_abs_y_r::] = log_line_abs_r[log_abs_y_r::]
    log_ems[0:log_ems_y_l] = log_line_ems_l[0:log_ems_y_l]
    log_ems[log_ems_y_r::] = log_line_ems_r[log_ems_y_r::]

    absorption[axis > 0] = np.exp(log_abs[axis > 0])
    emission[axis > 0] = np.exp(log_ems[axis > 0])
    absorption[axis < 0] = 0
    emission[axis < 0] = 0
    return absorption, emission, [min_wl, max_wl]


def load_target_power_spectral_density(
    energy,
    repetition_rate,
    filename,
    axis,
    d_axis,
    axis_scale,
    background,
    PSD_scale,
    interp_kind="linear",
    fill_value=0,
    input_log=False,
):
    """Load and normalize the native target power spectral density."""

    target = interpolate_data_from_file(
        filename,
        axis,
        axis_scale,
        1,
        interp_kind,
        fill_value,
        input_log=input_log,
    )
    target -= background
    target[target < 0] = 0
    target *= repetition_rate * energy / np.sum(target)
    target *= PSD_scale / d_axis
    return target


def get_ESD_and_PSD(lambda_window, spectrum, repetition_rate):
    energy_spectral_density = (
        spectrum * 2 * np.pi * const.c / lambda_window**2
    )
    power_spectral_density = energy_spectral_density * repetition_rate * 1e-6
    return energy_spectral_density, power_spectral_density


def Sellmeier(lambda_window_crop, f):
    """Calculate the native Sellmeier refractive-index curve."""

    lw = 1e6 * lambda_window_crop
    coeffs = np.loadtxt(f, skiprows=1)
    n_sq = 1
    for B, C in iter(coeffs):
        n_sq += B * lw**2 / (lw**2 - C**2)
    return np.sqrt(n_sq)


def fft_convolve(arr1, arr2):
    if arr1.shape != arr2.shape:
        raise ValueError("arr1 and arr2 must have the same shape.")
    conv = ifft(fft(arr1) * fft(arr2))
    return conv


def PCF_propagation_parameters_K_Saitoh(
    lambda_window_crop,
    grid_midpoint_crop,
    omega_window,
    a,
    b,
    c,
    d,
    hole_pitch,
    hole_diam_over_pitch,
    core_radius,
    Sellmeier_file,
):
    """Calculate the native empirical PCF propagation parameters."""

    material_ref_index = Sellmeier(
        lambda_window_crop, Sellmeier_file
    )
    n_central = material_ref_index[grid_midpoint_crop]

    A = np.zeros((4), dtype=float)
    B = np.zeros((4), dtype=float)
    for i in range(np.shape(a)[1]):
        A[i] = (
            a[0, i]
            + a[1, i] * (hole_diam_over_pitch) ** b[0, i]
            + a[2, i] * (hole_diam_over_pitch) ** b[1, i]
            + a[3, i] * (hole_diam_over_pitch) ** b[2, i]
        )
        B[i] = (
            c[0, i]
            + c[1, i] * (hole_diam_over_pitch) ** d[0, i]
            + c[2, i] * (hole_diam_over_pitch) ** d[1, i]
            + c[3, i] * (hole_diam_over_pitch) ** d[2, i]
        )

    V = A[0] + A[1] / (
        1 + A[2] * np.exp(A[3] * lambda_window_crop / hole_pitch)
    )
    W = B[0] + B[1] / (
        1 + B[2] * np.exp(B[3] * lambda_window_crop / hole_pitch)
    )

    n_FSM = np.sqrt(
        n_central**2
        - (
            lambda_window_crop * V / (2 * np.pi * core_radius)
        )
        ** 2
    )
    ref_index = np.sqrt(
        (
            lambda_window_crop * W / (2 * np.pi * core_radius)
        )
        ** 2
        + n_FSM**2
    )

    k = 2 * np.pi * material_ref_index / lambda_window_crop
    v_group = np.gradient(omega_window, k, edge_order=2)
    beta = 1 / v_group
    beta2_MAT = np.gradient(beta, omega_window, edge_order=2)
    D_MAT = -2 * np.pi * const.c * beta2_MAT / lambda_window_crop**2

    decimate = 1
    max_points = 512
    if grid_midpoint_crop > max_points:
        decimate = int(grid_midpoint_crop / max_points)

    tmp = np.gradient(
        ref_index[::decimate],
        lambda_window_crop[::decimate],
        edge_order=2,
    )
    tmp = np.gradient(
        tmp,
        lambda_window_crop[::decimate],
        edge_order=2,
    )
    D_WG = -1 * (lambda_window_crop[::decimate] / const.c) * tmp
    D = D_WG + D_MAT[::decimate]
    beta_2 = (
        -1
        * lambda_window_crop[::decimate] ** 2
        * D
        / (2 * np.pi * const.c)
    )

    if decimate > 1:
        f = interp1d(
            lambda_window_crop[::decimate],
            D,
            kind="quadratic",
            fill_value="extrapolate",
        )
        D = f(lambda_window_crop)
        f = interp1d(
            lambda_window_crop[::decimate],
            beta_2,
            kind="quadratic",
            fill_value="extrapolate",
        )
        beta_2 = f(lambda_window_crop)
    return V, ref_index, D, beta_2


def savgol_gradient(y, dx, window_length, polyorder):
    dy_dx = savgol_filter(
        y,
        window_length=window_length,
        polyorder=polyorder,
        deriv=1,
        delta=dx,
    )
    return dy_dx


def Maclaurin_coefficients(
    y, x, dx, g, N, x_lims, window_length, polyorder=2
):
    """Retrieve the native derivative coefficients around the grid centre."""

    idx_min, _ = find_nearest(x_lims[0], x)
    idx_max, _ = find_nearest(x_lims[1], x)
    indices = None
    midpoint = None
    if (idx_max - idx_min) < (g.sim_idx.max() - g.sim_idx.min()):
        indices = np.arange(idx_min, idx_max + 1, 1)
        if g.midpoint not in indices:
            raise exceptions.GridCentreNotInMaclaurinSeriesDomain(
                "The specified domain for the Maclaurin series does not "
                "contain the grid central value. Please adjust the domain."
            )
        midpoint = np.argmin(np.abs(indices - g.midpoint))
    else:
        indices = g.sim_idx
        midpoint = g.sim_idx_midpoint

    betas = []
    betas.append(y[g.midpoint])
    b = savgol_gradient(y[indices], dx, window_length, polyorder)
    for i in range(N):
        betas.append(b[midpoint])
        if i < N - 1:
            b = savgol_gradient(b, dx, window_length, polyorder)

    return betas


def Taylor_expansion(coeffs, axis, axis_centre=0):
    TE = np.zeros_like(axis, dtype=np.complex128)
    for i, tc in enumerate(coeffs):
        TE += tc * (axis - axis_centre) ** i / math.factorial(i)
    return TE


__all__ = [
    "Maclaurin_coefficients",
    "PCF_propagation_parameters_K_Saitoh",
    "Sellmeier",
    "Taylor_expansion",
    "check_dict_keys",
    "fft_convolve",
    "find_nearest",
    "get_FWe2M",
    "get_ESD_and_PSD",
    "get_width",
    "interpolate_data_from_file",
    "load_Raman",
    "load_cross_sections",
    "load_target_power_spectral_density",
    "savgol_gradient",
    "swap_halves",
]
