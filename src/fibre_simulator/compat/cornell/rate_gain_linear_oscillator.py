"""Literal CPU port of Cornell MMTools' two-direction rate-equation amplifier.

GPL-v3 lineage.  Contract: docs/contracts/cornell-linear-oscillator.md.
A fibre crossed both ways sees, on each pass, the field and the noise that the
previous pass left travelling backwards; they are read, never advanced.
"""

from __future__ import annotations

import numpy as np

from .propagation import (
    _center,
    _drop_zero_imaginary,
    _number,
    _pages,
    _PropagationError,
    _struct,
    _true,
)
from .rate_gain_propagation import (
    _format_g,
    _ion_shape,
    _populations_out,
    _powers_out,
    _pump_direction,
    _recentre,
    _reject_progress_bar,
    _store_populations,
)
from .rate_gain_stepping import (
    _add_spontaneous_emission,
    _half_gain,
    _last_plane,
    _mpa_iterations,
    solve_gain_rate_eqn_linear_oscillator,
)
from ._step_arithmetic import fft, product
from .stepping import _fft, _ifft, _nonlinear, _reject_gpu


def stepping_RK4IP_rategain_linear_oscillator(
    A0w, A0_backward, Power_pump_forward, Power_pump_backward,
    Power_ASE_forward, Power_ASE_backward, N0, dt, sim, n2_prefactor, SK_info,
    SRa_info, SRb_info, Omega, D, haw, hbw, At_noise, gain_rate_eqn,
):
    """Take one RK4IP step; both pumps and the forward emission move together."""

    _reject_gpu(sim)
    num_modes = A0w.shape[1]
    dz = sim["dz"]

    def dAdz(Aw):
        return product(n2_prefactor, _ifft(_nonlinear(
            _fft(Aw) + At_noise, sim, SK_info, SRa_info, SRb_info, haw, hbw,
            num_modes,
        )))

    with np.errstate(all="ignore"):
        forward, backward, ase, Power_SE, G, N = (
            solve_gain_rate_eqn_linear_oscillator(
                sim, gain_rate_eqn, N0, A0w, A0_backward, Power_pump_forward,
                Power_pump_backward, Power_ASE_forward, Power_ASE_backward,
                Omega, dt,
            )
        )
        phase = np.exp(D + _half_gain(G))
        A_IP = product(phase, A0w)
        a1 = product(phase, dAdz(A0w))
        a2 = dAdz(A_IP + a1 * (dz / 2))
        a3 = dAdz(A_IP + a2 * (dz / 2))
        a4 = dAdz(product(phase, A_IP + a3 * dz))
        A1w = product(phase, A_IP + (a1 + 2 * a2 + 2 * a3) * (dz / 6)) + a4 * (dz / 6)
        if _true(gain_rate_eqn["include_ASE"]) and np.any(np.abs(A1w) > 0):
            A1w = _add_spontaneous_emission(A1w, Power_SE, dt)
    return A1w, forward, backward, ase, N


def stepping_MPA_MMrategain_linear_oscillator(
    A0w, A0_backward, Power_pump_forward, Power_pump_backward,
    Power_ASE_forward, Power_ASE_backward, N0, dt, sim, n2_prefactor, SK_info,
    SRa_info, SRb_info, Omega, D, haw, hbw, At_noise, gain_rate_eqn,
):
    """Take one MPA step; both pumps and the forward emission move together."""

    _reject_gpu(sim)
    state = {
        "forward": Power_pump_forward, "backward": Power_pump_backward,
        "ase": Power_ASE_forward,
    }

    def gain(Aw):
        # The powers of every plane are the start of the next inner iteration.
        (state["forward"], state["backward"], state["ase"], state["SE"], G,
         state["N"]) = solve_gain_rate_eqn_linear_oscillator(
            sim, gain_rate_eqn, N0, Aw, A0_backward, state["forward"],
            state["backward"], state["ase"], Power_ASE_backward, Omega, dt,
        )
        return G

    with np.errstate(all="ignore"):
        full = _mpa_iterations(
            A0w, sim, SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
            n2_prefactor, D, sim["small_dz"], gain, False,
        )[0]
        A1w = product(D["pos"][:, :, -1], full)
        if _true(gain_rate_eqn["include_ASE"]) and np.any(np.abs(A1w) > 0):
            A1w = _add_spontaneous_emission(A1w, _last_plane(state["SE"]), dt)
    return (
        A1w, _last_plane(state["forward"]), _last_plane(state["backward"]),
        _last_plane(state["ase"]), _last_plane(state["N"]),
    )


_STEPS = {
    "RK4IP": "stepping_RK4IP_rategain_linear_oscillator",
    "MPA": "stepping_MPA_MMrategain_linear_oscillator",
}


def _planes_in_memory(sim, gain, Nt, num_modes, num_zPoints):
    """Planes the source keeps at once: all of them, or one segment.

    Its estimate counts a structure as one number, and is made whether a GPU is
    asked for or not.
    """

    numbers = (
        4 * Nt * num_modes * num_zPoints + 2 * num_zPoints
        + Nt * num_modes**2 * _number(sim["MPA"]["M"]) + 2 * Nt + 1
        + sum(np.size(gain[key]) for key in ("N_total", "FmFnN", "GammaN"))
    )
    segments = np.ceil(numbers * 16 / _number(gain["memory_limit"]))
    return int(num_zPoints if segments == 1 else np.ceil(num_zPoints / segments))


def _sweep(
    sim, gain, num_zPoints, save_points, persave, start, pump_at_input,
    n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw, hbw, At_noise,
    signal_fields_backward, Power_ASE_backward,
):
    """Cornell's ``gain_propagate``: one crossing for one guess of the pump.

    Returns fields, both pumps, forward emission, delays and populations.
    """

    fields, dt = start["fields"], start["dt"]
    Nt, num_modes = fields.shape
    kept = _planes_in_memory(sim, gain, Nt, num_modes, num_zPoints)
    centering = _true(sim["pulse_centering"])
    levels = len(gain["energy_levels"]) - 1
    T_delay_out = np.zeros((save_points, 1))
    T_delay = 0.0
    if centering:
        TCenter = _center(fields, Nt)
        # Without any field the centre is not a number, and stays the delay.
        T_delay = TCenter * dt
        if not np.isnan(TCenter):
            fields = np.roll(fields, -int(TCenter), axis=0)
    T_delay_out[0] = T_delay

    forward, backward = 0.0, 0.0
    if gain["pump_direction"] in ("co", "bi"):
        forward = gain["copump_power"]
    if gain["pump_direction"] in ("counter", "bi"):
        backward = pump_at_input
    if _true(gain["include_ASE"]):
        ase = np.asarray(start["ASE"]).T[None, None, :, None, :]
    elif _true(gain["ignore_ASE"]):
        ase = np.zeros((1, 1))
    else:
        ase = np.zeros((1, 1, num_modes, 1, Nt))
    last_A = _ifft(fields)
    signal_fields, Power_ASE_forward = [last_A], [ase]
    Power_pump_forward = [forward] + [0.0] * (save_points - 1)
    Power_pump_backward = [backward] + [0.0] * (save_points - 1)

    N = np.zeros((*_ion_shape(gain), save_points, levels))
    _reject_progress_bar(sim, "GMMNLSE_propagate:ProgressBarNameError")
    last_N = np.zeros((*_ion_shape(gain), 1, 1, 1, 1, 1, levels))
    step = globals()[_STEPS[sim["step_method"]]]

    for plane in range(1, num_zPoints):
        behind = plane - 1
        ase_backward = Power_ASE_backward[behind]
        field_backward = signal_fields_backward[behind]
        last_A, forward, backward, ase, last_N = step(
            last_A, field_backward, forward, backward, ase, ase_backward, last_N,
            dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw,
            hbw, At_noise, gain,
        )
        if plane % persave == 0:
            Power_pump_forward[plane // persave] = forward
            Power_pump_backward[plane // persave] = backward
        Power_ASE_forward.append(ase)
        # Stored before the recentring below, as in the source.
        signal_fields.append(last_A)
        if plane == num_zPoints - 1:
            last_N = solve_gain_rate_eqn_linear_oscillator(
                sim, gain, last_N, last_A, field_backward, forward, backward,
                ase, ase_backward, Omega, dt,
            )[-1]
            _store_populations(N, -1, last_N)
            N = N / np.max(gain["N_total"])
        # Saved at every step, the last page but one escapes the division.
        if behind % persave == 0:
            _store_populations(N, behind // persave, last_N)
        if np.any(np.isnan(last_A)):
            raise _PropagationError(
                "SteppingCaller_rategain_linear_oscillator:NaNError",
                "NaN field encountered, aborting.\n"
                "Possible reason is that the nonlinear length is too close to "
                "the large step size.",
            )
        if centering:
            last_A, _, At_noise, moved = _recentre(last_A, None, At_noise, Nt, dt)
            T_delay = T_delay + moved
            if plane % persave == 0:
                T_delay_out[plane // persave] = T_delay
        if (plane + 1) % kept == 0 and plane + 1 < num_zPoints:
            raise _PropagationError(
                "", "the planes exceed memory_limit: the source sends the next "
                "ones to a GPU, even with gpu_yes = false; give a larger one",
            )
    return (
        signal_fields, Power_pump_forward, Power_pump_backward,
        Power_ASE_forward, T_delay_out, N,
    )


def SteppingCaller_rategain_linear_oscillator(
    sim, gain_rate_eqn, num_zPoints, save_points, num_zPoints_persave,
    initial_condition, n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw,
    hbw, At_noise, saved_data,
):
    """Cross the fibre once more, against what the previous pass left in it.

    ``initial_condition["Power"]["ASE"]`` is in FFT order here.  Returns fields
    both ways, delays, powers, populations and the planes for the next pass.
    """

    sim = _struct(sim, "sim")
    gain = dict(gain_rate_eqn)
    num_zPoints = int(_number(num_zPoints))
    save_points = int(_number(save_points))
    persave = int(_number(num_zPoints_persave))
    start = {
        "fields": _pages(initial_condition["fields"])[:, :, -1],
        "dt": _number(initial_condition["dt"]),
    }
    if _true(gain["include_ASE"]):
        start["ASE"] = initial_condition["Power"]["ASE"]["forward"]
    gain["pump_direction"] = direction = _pump_direction(gain)
    target = np.float64(_number(gain["counterpump_power"]))
    verbose = _true(gain["verbose"])

    # Every plane after an ordinary first pass, one value after this one.
    guess = saved_data["Power_pump_backward"]
    guess = np.float64(_number(guess[0] if isinstance(guess, list) else guess))
    Power_ASE_backward = saved_data["Power_ASE_backward"]
    signal_fields_backward = saved_data["signal_fields_backward"]

    def sweep(pump_at_input):
        return _sweep(
            sim, gain, num_zPoints, save_points, persave, start, pump_at_input,
            n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw, hbw,
            At_noise, signal_fields_backward, Power_ASE_backward,
        )

    iterations = 1

    def report(power):
        if verbose:
            print(
                f"Gain rate equation, iteration {iterations}: counterpump power "
                f"(at seed output end) = {_format_g(power)}(W)"
            )

    with np.errstate(all="ignore"):
        if direction == "co":
            result = sweep(guess)
        else:
            left = right = left_ratio = right_ratio = 0.0
            # The same guess gives the same power again, unless the random phases
            # of the emission move it; the source would wait for that for ever.
            # A guess that is not a number gives none, whatever the phases.
            stuck, again = 0, 20 if _true(gain["include_ASE"]) else 0
            while (left == 0 or right == 0) or left_ratio < 0.5 or right_ratio > 2:
                result = sweep(guess)
                reached = np.float64(_number(result[2][-1]))
                if reached < target:
                    left, left_reached = guess, reached
                    left_ratio = left_reached / target
                    guess = guess * max(1.5 / left_ratio, 1.5)
                elif reached > target:
                    right, right_reached = guess, reached
                    right_ratio = right_reached / target
                    guess = guess * min(1 / right_ratio / 1.5, 1 / 1.5)
                elif np.isnan(guess) or stuck == again:
                    raise NotImplementedError(
                        "Cornell's search of the counter-pump never ends here: "
                        + ("the power reached is not a number, as after a pass that "
                           "left no pump at this end" if np.isnan(reached) else
                           "a guess reached the exact power while bracketing")
                    )
                else:
                    stuck += 1
                    continue
                report(reached)
                iterations += verbose
            tolerance = min(_number(gain["tol"]), 0.01)
            while (
                abs(reached - target) / target > tolerance
                and iterations <= _number(gain["max_iterations"])
            ):
                middle = left * (right_reached - target) / (
                    right_reached - left_reached
                ) + right * (target - left_reached) / (right_reached - left_reached)
                result = sweep(middle)
                reached = np.float64(_number(result[2][-1]))
                if reached > target:
                    right, right_reached = middle, reached
                else:
                    left, left_reached = middle, reached
                report(reached)
                iterations += 1

        signal_fields, forward, backward, Power_ASE_forward, T_delay_out, N = result
        saved = slice(0, num_zPoints, persave)

        def in_time(planes):
            return _drop_zero_imaginary(
                fft(np.stack(planes[saved], axis=2))
            )

        def spectra(planes):
            # From (1, 1, modes, 1, Nt) per plane to (Nt, modes, saves), in order.
            pages = [np.asarray(ase, dtype=float) for ase in planes[saved]]
            pages = [p.reshape(p.shape + (1,) * (5 - p.ndim)) for p in pages]
            return np.fft.fftshift(
                np.stack([p[0, 0, :, 0, :].T for p in pages], axis=2), axes=0
            )

        fields_out = {
            "forward": in_time(signal_fields),
            "backward": in_time(signal_fields_backward),
        }
        Power = {
            "pump": {
                "forward": _powers_out(forward), "backward": _powers_out(backward),
            },
            "ASE": {
                "forward": spectra(Power_ASE_forward),
                "backward": spectra(Power_ASE_backward),
            },
        }
    # The next pass comes the other way.  Only these three planes are renewed.
    saved_data = {
        **saved_data,
        "Power_pump_backward": forward[-1],
        "Power_ASE_backward": Power_ASE_forward[::-1],
        "signal_fields_backward": signal_fields[::-1],
    }
    return fields_out, T_delay_out, Power, _populations_out(N), saved_data


__all__ = [
    "SteppingCaller_rategain_linear_oscillator",
    "stepping_MPA_MMrategain_linear_oscillator",
    "stepping_RK4IP_rategain_linear_oscillator",
]
