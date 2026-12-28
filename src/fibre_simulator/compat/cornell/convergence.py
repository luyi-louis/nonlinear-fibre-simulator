"""Faithful CPU port of Cornell's oscillator convergence helper."""

from __future__ import annotations

import numpy as np


def _matlab_array(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, array.size)
    return array


def _first_nonsingleton_axis(array):
    return next(
        (axis for axis, size in enumerate(array.shape) if size != 1),
        0,
    )


def _matlab_ifft(values):
    array = _matlab_array(values)
    axis = _first_nonsingleton_axis(array)
    if array.shape[axis] == 0:
        return array.copy()
    transformed = np.fft.ifft(array, axis=axis)
    if array.dtype in (np.dtype("float32"), np.dtype("complex64")):
        transformed = transformed.astype(np.complex64)
    return transformed


def _energy_vector(values):
    return np.asarray(values).reshape(-1, order="F")


def _relative_diff(values):
    array = _energy_vector(values)
    difference = np.diff(array)
    with np.errstate(all="ignore"):
        difference = difference[1:] / array[1:-1]
        central = (array[2:] - array[:-2]) / 2 / array[1:-1]
        return (difference + central) / 2


def _plot_results(energy, field, freq, time):
    import matplotlib.pyplot as plt

    field_array = _matlab_array(field)
    if field_array.ndim >= 3:
        field_array = field_array[:, :, -1]
    point_count = field_array.shape[0]
    time_vector = _energy_vector(time)
    dt = time_vector[1] - time_vector[0]
    factor_correct_unit = (point_count * dt) ** 2 / 1e3
    spectrum = (
        np.abs(np.fft.fftshift(_matlab_ifft(field_array), axes=0)) ** 2
        * factor_correct_unit
    )

    energy_vector = _energy_vector(energy)
    energy_figure = plt.figure(num="Output energy")
    energy_axes = energy_figure.add_subplot(1, 1, 1)
    energy_axes.plot(
        np.arange(1, energy_vector.size + 1), energy_vector, linewidth=2
    )
    energy_axes.set_ylabel("Energy (nJ)")
    energy_axes.set_xlabel("Round trip")
    energy_axes.tick_params(labelsize=14)

    frequency_vector = _energy_vector(freq)
    field_figure = plt.figure(num="Output field")
    spectrum_axes = field_figure.add_subplot(1, 2, 1)
    spectrum_axes.plot(frequency_vector, spectrum, linewidth=2)
    spectrum_axes.set_xlim(np.min(frequency_vector), np.max(frequency_vector))
    spectrum_axes.set_xlabel("Frequency (THz)")
    spectrum_axes.set_ylabel("Intensity (nJ/THz)")
    spectrum_axes.grid(True)
    spectrum_axes.tick_params(labelsize=14)

    pulse_axes = field_figure.add_subplot(1, 2, 2)
    pulse_axes.plot(time_vector, np.abs(field_array) ** 2, linewidth=2)
    pulse_axes.set_xlim(np.min(time_vector), np.max(time_vector))
    pulse_axes.set_xlabel("Time (ps)")
    pulse_axes.set_ylabel("Intensity (W)")
    pulse_axes.grid(True)
    pulse_axes.tick_params(labelsize=14)
    return energy_figure, field_figure


def check_convergence(
    energy,
    field,
    freq,
    t,
    *optional,
    nargout=2,
):
    """Apply Cornell's energy-convergence rule and optional diagnostic plots.

    ``nargout`` explicitly adapts MATLAB's call-site output arity.  With two
    requested outputs and plotting disabled, the native undefined-``fig``
    failure is preserved.
    """

    if nargout not in (1, 2):
        raise ValueError("nargout must be 1 or 2")
    if len(optional) > 4:
        raise ValueError("It takes only at most 4 optional inputs")

    optional_arguments = [1e-5, True, 1]
    optional_arguments[: len(optional)] = optional
    tolerance, plot_yes, reset_index = optional_arguments[:3]
    reset_scalar = np.asarray(reset_index).item()

    energies = _energy_vector(energy)
    nonzero = np.flatnonzero(energies != 0)
    converged_yes = False
    if nonzero.size == 0:
        round_trip_count0 = None
        energy0 = energies[:0]
        considered_energy = energies[:0]
        round_trip_count = None
    else:
        round_trip_count0 = int(nonzero[-1]) + 1
        energy0 = energies[:round_trip_count0]
        if (
            not np.isfinite(reset_scalar)
            or reset_scalar != np.fix(reset_scalar)
            or reset_scalar < 1
        ):
            raise IndexError(
                "subscripts must be either integers 1 to (2^63)-1 or logicals"
            )
        reset = int(reset_scalar)
        considered_energy = energies[reset - 1 : round_trip_count0]
        round_trip_count = round_trip_count0 - reset + 1

    if round_trip_count is not None and round_trip_count > 5:
        difference = _relative_diff(considered_energy)
        considered_difference = difference[
            round_trip_count - 5 : round_trip_count - 2
        ]
        converged_yes = not np.any(
            np.abs(considered_difference) > np.asarray(tolerance)
        )

    figures = None
    if bool(np.asarray(plot_yes).item()):
        figures = _plot_results(energy0, field, freq, t)

    if nargout == 1:
        return bool(converged_yes)
    if figures is None:
        raise UnboundLocalError("'fig' undefined near line 1, column 25")
    return bool(converged_yes), figures


__all__ = ["check_convergence"]
