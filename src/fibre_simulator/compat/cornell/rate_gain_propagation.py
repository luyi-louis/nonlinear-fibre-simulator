"""Literal CPU orchestration of Cornell MMTools' rate-equation amplifiers.

GPL-v3 lineage.  Contract: docs/contracts/cornell-rate-gain-propagation.md.
CUDA, the progress window and the convergence figure are explicit boundaries,
never silent fallbacks.  From its second pass on, a linear oscillator goes to
rate_gain_linear_oscillator.py.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from . import rate_gain_stepping
from .algorithm_noise import shot_noise
from .gain_rate_solver import solve_gain_rate_eqn
from .propagation import (
    _center,
    _drop_zero_imaginary,
    _find_range_D,
    _number,
    _operators,
    _pages,
    _PropagationError,
    _save_count,
    _step_method,
    _struct,
    _true,
)
from ._step_arithmetic import fft, ifft, power as _intensity, total
from .srsk import calc_SRSK
from .stepping import _calc_total_energy


def _is_empty(value):
    return value is None or (
        not isinstance(value, dict) and np.asarray(value).size == 0
    )


def _reject_progress_bar(sim, identifier):
    if _true(sim["progress_bar"]):
        if not isinstance(sim.get("progress_bar_name", ""), str):
            raise _PropagationError(
                identifier, '"sim.progress_bar_name" should be a string.'
            )
        raise NotImplementedError(
            "Cornell's progress window is outside the computing profile; "
            'set "sim.progress_bar" to false'
        )


def _pump_direction(gain):
    """Name the pumping scheme; no pump at all counts as co-pumping."""

    counter = _number(gain["counterpump_power"]) != 0
    if _number(gain["copump_power"]) == 0:
        return "counter" if counter else "co"
    return "bi" if counter else "co"


def _centred_input(fields, Nt, dt):
    """Return the input centred in its window and the delay this costs."""

    TCenter = _center(fields, Nt)
    if np.isnan(TCenter) or TCenter == 0:
        return fields, 0.0
    return np.roll(fields, -int(TCenter), axis=0), TCenter * dt


def _recentre(field, a5, At_noise, Nt, dt):
    """Centre the pulse in flight, with the frozen noise and ``a5``."""

    in_time = fft(field)
    TCenter = _center(in_time, Nt)
    if np.isnan(TCenter) or TCenter == 0:
        return field, a5, At_noise, 0.0
    shift = -int(TCenter)
    if a5 is not None:
        a5 = ifft(np.roll(fft(a5), shift, axis=0))
    field = ifft(np.roll(in_time, shift, axis=0))
    return field, a5, np.roll(At_noise, shift, axis=0), TCenter * dt


def _ion_shape(gain):
    """MATLAB size of ``N_total``: a scalar is a (1, 1) array."""

    return np.shape(gain["N_total"]) or (1, 1)


def _store_populations(N, page, last_N):
    """``N(:,:,page,:) = permute(last_N,[1,2,3,8,5,6,7,4])``."""

    values = np.asarray(last_N)
    values = values.reshape(values.shape + (1,) * (8 - values.ndim))
    if values.shape[5] != 1:
        raise _PropagationError(
            "",
            f"populations on {values.shape[5]} MPA planes do not fit one "
            "saved page",
        )
    N[:, :, page, :] = values[:, :, 0, 0, 0, 0, 0, :]


def _populations_out(N):
    return N[:, :, :, 0] if N.shape[3] == 1 else N


def _abort_on_nan(field, caller):
    if np.any(np.isnan(field)):
        raise _PropagationError(
            f"{caller}:NaNError",
            "NaN field encountered, aborting.\n"
            "Reduce the step size or increase the temporal or frequency window.",
        )


def _powers_out(powers):
    """``cell2mat`` along z of one pump power per save point."""

    return np.array([_number(power) for power in powers], dtype=float).reshape(
        1, 1, -1
    )


# ------------------------------- adaptive step -------------------------------
def _adaptive_sweep(
    direction, sim, gain, save_points, save_z, Nt, n2_prefactor, Omega, D_op,
    SK_info, SRa_info, SRb_info, haw, hbw, At_noise, initial_condition,
    input_Power_pump_backward,
):
    """Cornell's ``gain_propagate`` of the adaptive caller."""

    sim = _struct(sim, "sim")
    fields = initial_condition["fields"]
    dt = initial_condition["dt"]
    dummy_var = np.zeros(fields.shape)
    centering = _true(sim["pulse_centering"])
    counterpump = _number(gain["counterpump_power"])
    save_z = np.array(save_z, dtype=float).reshape(-1, 1)
    save_dz = np.zeros((save_points, 1))
    T_delay_out = np.zeros((save_points, 1))
    T_delay = 0.0
    if centering:
        fields, T_delay = _centred_input(fields, Nt, dt)
    T_delay_out[0] = T_delay

    levels = len(gain["energy_levels"]) - 1
    if direction == "forward":
        last_A = ifft(fields)
        signal_fields = [last_A] + [np.zeros(fields.shape)] * (save_points - 1)
        Power_pump_forward = [gain["copump_power"]] + [0.0] * (save_points - 1)
        Power_pump_backward = [input_Power_pump_backward] + [0.0] * (save_points - 1)
        last_forward, last_backward = Power_pump_forward[0], Power_pump_backward[0]
    else:
        last_backward = gain["counterpump_power"]
    N = np.zeros((*_ion_shape(gain), save_points, levels))
    _reject_progress_bar(sim, "SteppingCaller_adaptive_rategain:ProgressBarNameError")

    if "max_dz" not in sim["adaptive_dz"]:
        sim["adaptive_dz"]["max_dz"] = _number(sim["save_period"]) / 10
    max_dz = _number(sim["adaptive_dz"]["max_dz"])
    sim["dz"] = min(1e-6, max_dz)
    save_dz[0] = sim["dz"]

    z = 0.0
    save_i = 1
    a5 = p5 = None
    last_N = np.zeros((*_ion_shape(gain), 1, 1, 1, 1, 1, levels))
    ready_save_N = False
    step = getattr(
        rate_gain_stepping, f"stepping_{sim['step_method']}_rategain_adaptive"
    )
    while z + np.spacing(z) < save_z[-1, 0]:
        if direction == "backward":
            previous, previous_p5 = last_backward, p5
            while True:
                last_backward, p5, last_N, opt_dz, success = (
                    rate_gain_stepping.pumpStepping_RK4IP_rategain_adaptive(
                        sim, gain, last_backward, p5, last_N, Omega, dt, dummy_var,
                    )
                )
                if success:
                    break
                last_backward, p5 = previous, previous_p5
                sim["dz"] = opt_dz
            z = z + sim["dz"]
            sim["dz"] = np.fmin.reduce([opt_dz, save_z[-1, 0] - z, max_dz])
            continue

        # Only the field and a5 return to their last accepted value: a rejected
        # step leaves its own pump powers and populations to the next attempt.
        previous_A, previous_a5 = last_A, a5
        while True:
            last_A, a5, last_forward, last_backward, opt_dz, success, last_N = step(
                last_A, last_N, dt, sim, gain, SK_info, SRa_info, SRb_info, haw,
                hbw, At_noise, n2_prefactor, Omega, D_op, last_forward,
                last_backward, a5, dummy_var,
            )
            if success:
                break
            if opt_dz < 1e-10:
                raise _PropagationError(
                    "SteppingCaller_adaptive_rategain:adaptiveRK4IPError",
                    "Adaptive RK4IP continues to fail.\n"
                    "Check simulation parameters.",
                )
            last_A, a5 = previous_A, previous_a5
            sim["dz"] = opt_dz
        last_dz = sim["dz"]
        _abort_on_nan(last_A, "SteppingCaller_adaptive_rategain")

        if centering:
            last_A, a5, At_noise, moved = _recentre(last_A, a5, At_noise, Nt, dt)
            T_delay = T_delay + moved

        z = z + sim["dz"]
        candidates = [opt_dz, save_z[-1, 0] - z, max_dz]
        eff_range_D = _find_range_D(_intensity(last_A), np.imag(D_op))
        if eff_range_D is not None:
            quarter_beat = 2 * np.pi / eff_range_D / 4
            if sim["step_method"] == "MPA":
                quarter_beat = quarter_beat * _number(sim["MPA"]["M"])
            candidates.append(quarter_beat)
        sim["dz"] = np.fmin.reduce(np.asarray(candidates, dtype=float))

        if z == last_dz:
            ready_save_N = True
        finished = z >= save_z[-1, 0] - np.spacing(z)
        if finished:
            sim["small_dz"] = sim["dz"] / _number(sim["MPA"]["M"])
            if counterpump == 0:
                last_N = solve_gain_rate_eqn(
                    "forward", sim, gain, last_N, last_A, dummy_var,
                    last_forward, dummy_var, dummy_var, dummy_var, Omega, dt,
                    False,
                )[-1]
            else:
                last_N = rate_gain_stepping.solve_gain_rate_eqn_linear_oscillator(
                    sim, gain, last_N, last_A, dummy_var, last_forward,
                    last_backward, dummy_var, dummy_var, Omega, dt,
                )[-1]
            _store_populations(N, -1, last_N)
            N = N / np.max(gain["N_total"])
        # The populations of a saved point come with the step that leaves it.
        # When that step is the last one, this page escapes the division above.
        if ready_save_N:
            _store_populations(N, save_i - 1, last_N)
            ready_save_N = False
        if z >= save_z[save_i, 0] - np.spacing(z):
            save_z[save_i] = z
            save_dz[save_i] = last_dz
            Power_pump_forward[save_i] = last_forward
            Power_pump_backward[save_i] = last_backward
            signal_fields[save_i] = last_A
            ready_save_N = True
            T_delay_out[save_i] = T_delay
            save_i = save_i + 1

        if np.all(np.asarray(last_backward) > counterpump * 1.5):
            # Pumped far too much: stop here and extrapolate to the far end.
            b = _number(input_Power_pump_backward) - 1
            a = np.log(_number(last_backward) - b) / z
            if save_i >= 4:
                raise NotImplementedError(
                    "an abandoned counter-pumped sweep with four save points or "
                    "more needs MATLAB's robust fit(), which is not ported; give "
                    "fewer save points"
                )
            Power_pump_backward[-1] = np.exp(a * save_z[-1, 0]) + b
            warnings.warn(
                "Please increase the number of save points so that the code can "
                "find the counterpumping power at the input with MATLAB "
                '"fit()" faster and more accurate.',
                RuntimeWarning, stacklevel=2,
            )
            break

    if direction == "backward":
        return last_backward
    return (
        signal_fields, Power_pump_forward, Power_pump_backward, save_z, save_dz,
        T_delay_out, N,
    )


def SteppingCaller_adaptive_rategain(
    sim, gain_rate_eqn, save_z0, save_points, initial_condition, n2_prefactor,
    Omega, D_op, SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
):
    """Run Cornell's adaptive amplifier and search its counter-pump power.

    Returns fields, powers, z, dz, delays and populations.
    """

    sim = _struct(sim, "sim")
    gain = dict(gain_rate_eqn)
    for option, identifier, message in (
        ("linear_oscillator", "settingsError",
         'Adaptive-step method doesn\'t support "linear_oscillator".'),
        ("include_ASE", "propagationDirectionError",
         "Adaptive scheme works only for cases without ASE."),
        ("reuse_data", "propagationDirectionError",
         "Adaptive scheme works only for cases without reusing the data (for an "
         "oscillator to converge faster)."),
    ):
        if _true(gain[option]):
            raise _PropagationError(f"GMMNLSE_adaptive_rategain:{identifier}", message)

    fields = _pages(initial_condition["fields"])[:, :, -1]
    initial_condition = {
        **initial_condition, "fields": fields, "dt": _number(initial_condition["dt"])
    }
    save_points = int(_number(save_points))
    gain["pump_direction"] = direction = _pump_direction(gain)
    target = np.float64(_number(gain["counterpump_power"]))

    def sweep(way, save_z, pump_at_input):
        return _adaptive_sweep(
            way, sim, gain, save_points, save_z, fields.shape[0], n2_prefactor,
            Omega, D_op, SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
            initial_condition, pump_at_input,
        )

    iterations = 1

    def report(power):
        if _true(gain["verbose"]):
            print(
                f"Gain rate equation, iteration {iterations}: counterpump power "
                f"(at seed output end) = {_format_g(power)}(W)"
            )

    with np.errstate(all="ignore"):
        # Without any field, the backward pump gives a first guess of what is
        # left of it at the pulse-input end.
        guess = 0.0
        if direction != "co":
            guess = np.float64(_number(sweep("backward", save_z0, None)))
        left = right = 0.0
        left_ratio = right_ratio = 0.0
        while (left == 0 or right == 0) or (left_ratio < 0.5 or right_ratio > 2):
            result = sweep("forward", save_z0, guess)
            if direction == "co":
                break
            reached = np.float64(_number(result[2][-1]))
            if reached < target:
                left, left_reached = guess, reached
                left_ratio = left_reached / target
                guess = guess * max(1.5 / left_ratio, 1.5)
                report(reached)
                iterations += _true(gain["verbose"])
            elif reached > target:
                right, right_reached = guess, reached
                right_ratio = right_reached / target
                guess = guess * min(1 / right_ratio / 1.5, 1 / 1.5)
                report(reached)
                iterations += _true(gain["verbose"])
        while (
            direction != "co"
            and abs(reached - target) / target > _number(gain["tol"])
            and iterations <= _number(gain["max_iterations"])
        ):
            middle = left * (right_reached - target) / (
                right_reached - left_reached
            ) + right * (target - left_reached) / (right_reached - left_reached)
            # The positions already reached become the requested ones.
            result = sweep("forward", result[3], middle)
            reached = np.float64(_number(result[2][-1]))
            if reached > target:
                right, right_reached = middle, reached
            else:
                left, left_reached = middle, reached
            report(reached)
            iterations += 1

        signal, forward, backward, save_z, save_dz, T_delay_out, N = result
        A_out = fft(np.stack(signal, axis=2))
    Power = {
        "pump": {"forward": _powers_out(forward), "backward": _powers_out(backward)}
    }
    return (
        _drop_zero_imaginary(A_out), Power, save_z, save_dz, T_delay_out,
        _populations_out(N),
    )


def _format_g(value):
    """MATLAB's ``%7.6g``; it writes NaN and Inf with capitals."""

    if not np.isfinite(value):
        spelling = "NaN" if np.isnan(value) else "Inf" if value > 0 else "-Inf"
        return f"{spelling:>7s}"
    return f"{float(value):7.6g}"


# ------------------------------- constant step -------------------------------
_SAVED = (
    "signal_fields", "signal_fields_backward", "Power_pump_forward",
    "Power_pump_backward", "Power_ASE_forward", "Power_ASE_backward",
)


def _initial_planes(direction, gain, Nt, num_modes, num_zPoints, initial_condition):
    """Cornell's ``initialization``: one entry per z plane."""

    ignored = _true(gain["ignore_ASE"])
    included = _true(gain["include_ASE"])
    planes = {}
    silent = (
        np.zeros((1, 1)) if ignored else np.zeros((1, 1, num_modes, 1, Nt))
    )
    for way, position, power in (
        ("forward", 0, "copump_power"), ("backward", -1, "counterpump_power"),
    ):
        if direction not in (way, "both"):
            continue
        pump = [0.0] * num_zPoints
        if gain["pump_direction"] in (
            ("co", "bi") if way == "forward" else ("counter", "bi")
        ):
            pump[position] = gain[power]
        ase = [silent] * num_zPoints
        if included:
            ase[position] = initial_condition["ASE"][way].T[None, None, :, None, :]
        planes[f"Power_pump_{way}"] = pump
        planes[f"Power_ASE_{way}"] = ase
    if direction in ("forward", "both"):
        empty = np.zeros((Nt, num_modes))
        planes["signal_fields"] = [initial_condition["fields"]] + [empty] * (
            num_zPoints - 1
        )
    if direction == "both":
        # Only the linear oscillator fills it; a scalar means "no field".
        planes["signal_fields_backward"] = [0.0] * num_zPoints
    return planes


def SteppingCaller_rategain(
    sim, gain_rate_eqn, num_zPoints, save_points, num_zPoints_persave,
    initial_condition, n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw,
    hbw, At_noise, saved_data,
):
    """Run Cornell's constant-step amplifier, back and forth when needed.

    ``initial_condition["Power"]["ASE"]`` is in FFT order here.  Returns fields,
    delays, powers, populations and the planes to reuse.
    """

    sim = _struct(sim, "sim")
    gain = dict(gain_rate_eqn)
    time_fields = _pages(initial_condition["fields"])[:, :, -1]
    dt = _number(initial_condition["dt"])
    Nt, num_modes = time_fields.shape
    num_zPoints = int(_number(num_zPoints))
    save_points = int(_number(save_points))
    persave = int(_number(num_zPoints_persave))
    included = _true(gain["include_ASE"])
    verbose = _true(gain["verbose"])
    centering = _true(sim["pulse_centering"])
    levels = len(gain["energy_levels"]) - 1
    gain["pump_direction"] = _pump_direction(gain)
    start = {"fields": time_fields}
    if included:
        start["ASE"] = {
            way: np.asarray(initial_condition["Power"]["ASE"][way])
            for way in ("forward", "backward")
        }

    planes = _initial_planes("both", gain, Nt, num_modes, num_zPoints, start)
    need_to_load_saved_data = False
    first_iteration = True
    if _true(gain["reuse_data"]):
        first_iteration = _is_empty(saved_data)
        if not first_iteration:
            need_to_load_saved_data = True
            planes = {name: list(saved_data[name]) for name in _SAVED}

    step = getattr(rate_gain_stepping, f"stepping_{sim['step_method']}_rategain")

    def propagate(direction):
        """Cornell's nested ``gain_propagate``; the frozen noise starts afresh."""

        # Never true: every caller asks for saved data before a backward sweep.
        first_backward = direction == "backward" and not need_to_load_saved_data
        noise = At_noise
        T_delay_out = np.zeros((save_points, 1))
        T_delay = 0.0
        fields = time_fields
        if centering:
            fields, T_delay = _centred_input(fields, Nt, dt)
        T_delay_out[0] = T_delay
        planes.update(_initial_planes(
            direction, gain, Nt, num_modes, num_zPoints,
            {**start, "fields": ifft(fields)},
        ))
        N = np.zeros((*_ion_shape(gain), save_points, levels))
        _reject_progress_bar(sim, "GMMNLSE_propagate:ProgressBarNameError")
        last_N = np.zeros((*_ion_shape(gain), 1, 1, 1, 1, 1, levels))

        if direction == "backward":
            pump = planes["Power_pump_backward"][-1]
            ase = planes["Power_ASE_backward"][-1]
            for plane in range(num_zPoints - 2, -1, -1):
                pump, ase, last_N = solve_gain_rate_eqn(
                    "backward", sim, gain, last_N,
                    planes["signal_fields"][plane + 1],
                    planes["signal_fields_backward"][plane + 1],
                    planes["Power_pump_forward"][plane + 1], pump,
                    planes["Power_ASE_forward"][plane + 1], ase, Omega, dt,
                    first_backward,
                )
                planes["Power_pump_backward"][plane] = pump
                planes["Power_ASE_backward"][plane] = ase
            return T_delay_out, N

        pump = planes["Power_pump_forward"][0]
        ase = planes["Power_ASE_forward"][0]
        last_A = planes["signal_fields"][0]
        for plane in range(1, num_zPoints):
            behind = plane - 1
            field_backward = planes["signal_fields_backward"][behind]
            pump_backward = planes["Power_pump_backward"][behind]
            ase_backward = planes["Power_ASE_backward"][behind]
            last_A, pump, ase, last_N = step(
                last_A, field_backward, pump, pump_backward, ase, ase_backward,
                last_N, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info,
                Omega, D, haw, hbw, noise, gain, first_backward,
            )
            planes["Power_pump_forward"][plane] = pump
            planes["Power_ASE_forward"][plane] = ase
            # Stored before the recentring below, as in the source.
            planes["signal_fields"][plane] = last_A
            if plane == num_zPoints - 1:
                last_N = solve_gain_rate_eqn(
                    "forward", sim, gain, last_N, last_A, field_backward, pump,
                    pump_backward, ase, ase_backward, Omega, dt, first_backward,
                )[-1]
                _store_populations(N, -1, last_N)
                N = N / np.max(gain["N_total"])
            # Saved at every step, the last page but one escapes the division.
            if behind % persave == 0:
                _store_populations(N, behind // persave, last_N)
            _abort_on_nan(last_A, "SteppingCaller_rategain")
            if centering:
                last_A, _, noise, moved = _recentre(last_A, None, noise, Nt, dt)
                T_delay = T_delay + moved
                if plane % persave == 0:
                    T_delay_out[plane // persave] = T_delay
        return T_delay_out, N

    def energies():
        found = [
            np.float64(_calc_total_energy(planes["signal_fields"][-1], Nt, dt))
        ]
        if included:
            for way, end in (("forward", -1), ("backward", 0)):
                spectrum = np.asarray(planes[f"Power_ASE_{way}"][end])
                whole = total(spectrum.reshape(-1, order="F"), axis=0)
                found.append(whole / (Nt * dt))
        return found

    def report(iteration, found, ends):
        print(
            f"Gain rate equation, iteration {iteration}: pulse energy = "
            f"{_format_g(found[0])}(nJ)"
        )
        if included:
            for name, end, power in zip(("forward ", "backward"), ends, found[1:]):
                print(f"{'':33s}{name} ASE power{end} = {_format_g(power * 1e3)}(mW)")

    with np.errstate(all="ignore"):
        co_pumped = gain["pump_direction"] == "co"
        if not co_pumped:
            need_to_load_saved_data = True
            if first_iteration:
                propagate("backward")
        T_delay_out, N = propagate("forward")

        if not co_pumped or included:
            need_to_load_saved_data = True
            before = energies()
            if verbose:
                report(1, before, ("", ""))
            maximum = _number(gain["max_iterations"])
            tolerance = _number(gain["tol"])
            for iteration in range(2, int(np.floor(maximum)) + 1):
                propagate("backward")
                T_delay_out, N = propagate("forward")
                found = energies()
                if verbose:
                    report(iteration, found, (
                        " (at seed output end)", " (at seed input end) ",
                    ))
                settled = [
                    abs((new - old) / old) < tolerance
                    for new, old in zip(found, before)
                ]
                finished = bool(
                    (before[0] == 0 or settled[0])
                    and all(old != 0 for old in before[1:]) and all(settled[1:])
                )
                if verbose and iteration == 11 and not finished:
                    warnings.warn(
                        "Cornell's convergence figure is not drawn here",
                        RuntimeWarning, stacklevel=2,
                    )
                before = found
                if finished:
                    break
                if iteration == maximum:
                    warnings.warn(
                        "The iteration of forward and backward propagation of the "
                        "gain fiber doesn't converge to a steady state within "
                        f"{int(maximum)} iterations.\nPlease run it again with a "
                        "larger number of maximum iterations.",
                        RuntimeWarning, stacklevel=2,
                    )

        saved = slice(0, num_zPoints, persave)
        A_out = fft(np.stack(planes["signal_fields"][saved], axis=2))

    def spectra(name):
        # From (1, 1, modes, 1, Nt) per plane to (Nt, modes, saves), in order.
        pages = [np.asarray(ase, dtype=float) for ase in planes[name][saved]]
        pages = [page.reshape(page.shape + (1,) * (5 - page.ndim)) for page in pages]
        return np.fft.fftshift(
            np.stack([page[0, 0, :, 0, :].T for page in pages], axis=2), axes=0
        )

    Power = {
        "pump": {
            "forward": _powers_out(planes["Power_pump_forward"][saved]),
            "backward": _powers_out(planes["Power_pump_backward"][saved]),
        },
        "ASE": {
            "forward": spectra("Power_ASE_forward"),
            "backward": spectra("Power_ASE_backward"),
        },
    }
    if _true(gain["reuse_data"]):
        saved_data = {name: planes[name] for name in _SAVED}
        if _true(gain["linear_oscillator"]):
            # The next pass comes the other way: planes and roles are reversed.
            saved_data = {
                name: planes[other][::-1] for name, other in zip(_SAVED, (
                    "signal_fields", "signal_fields", "Power_pump_backward",
                    "Power_pump_forward", "Power_ASE_backward", "Power_ASE_forward",
                ))
            }
    return (
        _drop_zero_imaginary(A_out), T_delay_out, Power, _populations_out(N),
        saved_data,
    )


def _whole(count, message):
    """Cornell's one-ulp-tolerant whole number, then its rounded value."""

    ulp = np.spacing(abs(count))
    if (
        np.fmod(count, 1) and np.fmod(count + ulp, 1) and np.fmod(count - ulp, 1)
    ):
        raise _PropagationError("GMMNLSE_propagate:SizeIncommemsurateError", message)
    return int(np.floor(count + 0.5))


def GMMNLSE_propagate_without_adaptive(
    fiber, initial_condition, sim, gain_rate_eqn
):
    """Propagate one amplified field with steps of imposed length ``sim.dz``."""

    fiber = _struct(fiber, "fiber")
    initial_condition = _struct(initial_condition, "initial_condition")
    sim = _struct(sim, "sim")
    fields = _pages(initial_condition["fields"])[:, :, -1]
    sim = _step_method(sim)
    if _true(sim["gpu_yes"]):
        raise _PropagationError(
            "GMMNLSE_propagate_without_adaptive:GPUError",
            'No GPU is detected. Please set "sim.gpu_yes=false".',
        )

    length, dz = _number(fiber["L0"]), _number(sim["dz"])
    if _number(sim["save_period"]) == 0:
        sim["save_period"] = fiber["L0"]
    save_period = _number(sim["save_period"])
    num_zSteps = _whole(
        np.float64(length) / dz,
        f"The large step size is {dz:f} m and the fiber length is {length:f} m, "
        "which are not commensurate",
    )
    num_zPoints_persave = _whole(
        np.float64(save_period) / dz,
        f"The large step size is {dz:f} m and the save period is "
        f"{save_period:f} m, which are not commensurate",
    )
    num_saveSteps = _save_count(length, save_period)

    Nt, num_modes = fields.shape
    fiber, sim, step, Omega, D_op, n2_prefactor, haw, hbw, num_spatial_modes = (
        _operators(fiber, initial_condition, sim, fields)
    )
    if sim["step_method"] == "RK4IP":
        D = D_op * dz / 2
    else:
        extent = _number(sim["MPA"]["M"])
        sim["small_dz"] = dz / extent
        z = sim["small_dz"] * np.arange(extent + 1, dtype=float).reshape(1, 1, -1)
        Dz = D_op[:, :, np.newaxis] * z
        with np.errstate(all="ignore"):
            D = {"pos": np.exp(Dz), "neg": np.exp(-Dz)}
    SK_info, SRa_info, SRb_info = calc_SRSK(fiber, sim, num_spatial_modes)
    At_noise = shot_noise(Nt, step, sim, num_modes)

    start = {**initial_condition, "fields": fields, "dt": step}
    if _true(gain_rate_eqn["include_ASE"]):
        start["Power"] = {
            "ASE": {
                way: np.fft.ifftshift(
                    _pages(initial_condition["Power"]["ASE"][way])[:, :, -1], axes=0
                )
                for way in ("forward", "backward")
            }
        }
    both_ways = _true(gain_rate_eqn["linear_oscillator"])
    first_iteration = _is_empty(gain_rate_eqn.get("saved_data"))
    caller = SteppingCaller_rategain
    if both_ways and first_iteration:
        # A first guess of a self-consistent cavity need not be accurate.
        gain_rate_eqn = {
            **gain_rate_eqn, "tol": min(_number(gain_rate_eqn["tol"]) * 10, 0.01)
        }
    elif both_ways:
        # Imported here: rate_gain_linear_oscillator itself uses this module.
        from .rate_gain_linear_oscillator import (
            SteppingCaller_rategain_linear_oscillator as caller,
        )
    run_start = time.perf_counter()
    A_out, T_delay, Power, N, saved_data = caller(
        sim, gain_rate_eqn, num_zSteps + 1, num_saveSteps + 1,
        num_zPoints_persave, start, n2_prefactor, SK_info, SRa_info, SRb_info,
        Omega, D, haw, hbw, At_noise, gain_rate_eqn["saved_data"],
    )
    fulltime = time.perf_counter() - run_start
    if both_ways and first_iteration:
        A_out = {"forward": A_out, "backward": np.zeros(A_out.shape)}

    foutput = {
        "z": save_period * np.arange(num_saveSteps + 1, dtype=float).reshape(-1, 1),
        "fields": A_out,
        "dt": step,
        "betas": np.array(sim["betas"], copy=True),
        "seconds": fulltime,
        "t_delay": T_delay,
        "shot_noise": _drop_zero_imaginary(At_noise),
        "Power": Power,
        "population": N,
    }
    if _true(gain_rate_eqn["reuse_data"]):
        foutput["saved_data"] = saved_data
    return foutput


__all__ = [
    "GMMNLSE_propagate_without_adaptive",
    "SteppingCaller_adaptive_rategain",
    "SteppingCaller_rategain",
]
