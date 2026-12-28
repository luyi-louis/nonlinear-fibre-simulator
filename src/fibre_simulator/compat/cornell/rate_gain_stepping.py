"""Literal CPU ports of Cornell MMTools' steps with rate-equation gain.

GPL-v3 lineage.  Contract: docs/contracts/cornell-rate-gain-propagation.md.
RK4IP takes the gain with the dispersion, MPA takes it with the nonlinearity.
Pump and ASE powers keep the eight native axes of ``solve_gain_rate_eqn``.
"""

from __future__ import annotations

import numpy as np

from .algorithm_noise import _uniform_array
from .gain_rate_solver import (
    _interleave,
    _outer,
    _polarisations,
    _trim,
    solve_gain_rate_eqn,
    solve_gain_rate_eqn_helpers,
)
from ._step_arithmetic import log, power, product, total
from .stepping import _fft, _ifft, _nonlinear, _reject_gpu, _rk4ip_step

# The two-direction solver keeps an older Planck constant than the other one.
_H_TWO_DIRECTIONS = 6.62607004e-34
_EMPTY = np.zeros((0, 0))


class _SteppingError(ValueError):
    identifier = ""


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _number(value):
    return np.asarray(value).item()


def _last_plane(value):
    """``value(:,:,:,:,:,end,:,:)``: the last MPA plane, the axis kept."""

    array = np.asarray(value)
    return array if array.ndim < 6 else _trim(array[:, :, :, :, :, -1:])


def _half_gain(G):
    """Field gain over half a step, from the amplitude factor of the step."""

    return log(G) / 2


def _add_spontaneous_emission(A1w, Power_SE, dt):
    """Add one step of spontaneous emission with uniformly random phases."""

    Nt, num_modes = A1w.shape
    emitted = np.asarray(Power_SE)
    emitted = emitted.reshape(emitted.shape + (1,) * (5 - emitted.ndim))
    dP_SE = emitted[0, 0, :, 0, :].T / (Nt * dt)
    phase = np.exp(1j * 2 * np.pi * _uniform_array((Nt, num_modes)))
    return A1w + product(np.emath.sqrt(dP_SE), phase)


def solve_gain_rate_eqn_linear_oscillator(
    sim, gain_rate_eqn, N, signal_fields, signal_fields_backward,
    Power_pump_forward, Power_pump_backward, Power_ASE_forward,
    Power_ASE_backward, Omega, dt,
):
    """Advance both pumps by +dz: the backward one is solved with ``-dz``.

    Returns forward pump, backward pump, forward ASE, spontaneous emission,
    signal gain and populations.
    """

    gain = gain_rate_eqn
    solver = solve_gain_rate_eqn_helpers()
    dt = _number(dt)
    omega = np.asarray(Omega, dtype=float).reshape(-1)
    points = omega.size
    time_window = points * (dt * 1e-12)
    df = 1 / (points * dt)
    hbar = _H_TWO_DIRECTIONS / (2 * np.pi)
    E_photon = (hbar * 1e12) * (omega + 2 * np.pi * _number(sim["f0"]))
    E_photon = E_photon.reshape(1, 1, 1, 1, -1)

    scalar = _true(sim["scalar"])
    to_watt = np.sqrt(time_window / _number(gain["t_rep"]))

    def pages(field):
        field = np.asarray(field)
        return field.reshape(field.shape + (1,) * (3 - field.ndim))

    def tensor(field):
        field = field * to_watt
        if scalar:
            return _outer(field)
        one, two = _polarisations(field, 1)
        return _outer(one) + _outer(two)

    signal = pages(signal_fields)
    spatial_modes = signal.shape[1] if scalar else signal.shape[1] // 2
    AmAn = tensor(signal) + tensor(pages(signal_fields_backward))
    N = solver["solve_N"](
        sim, gain, N, gain["N_total"], E_photon, None, gain["overlap_factor"],
        gain["cross_sections_pump"], gain["cross_sections"], Power_pump_forward,
        Power_pump_backward, np.asarray(Power_ASE_forward) * df,
        np.asarray(Power_ASE_backward) * df, AmAn, False,
    )

    if sim["step_method"] == "RK4IP":
        dx, core_area = _EMPTY, np.pi * (_number(gain["core_diameter"]) / 2) ** 2
        dz = _number(sim["dz"])
    else:
        dx, core_area = _number(gain["mode_profile_dx"]), None
        dz = _number(sim["small_dz"])

    def power(field_type, dz, sections, overlap, P0=None, photon=None, Am=None):
        return solver["solve_Power"](
            field_type, scalar, dz * 1e6, dx, core_area, spatial_modes,
            gain["sponASE_spatial_modes"], overlap, sections, N, gain["N_total"],
            P0, photon, sim["cs"]["cs"], Am, gain["GammaN"], gain["FmFnN"],
            len(gain["energy_levels"]), gain["plusminus"], gain["N_idx"],
        )

    pump_sections, sections = gain["cross_sections_pump"], gain["cross_sections"]
    overlaps = gain["overlap_factor"]
    forward = power("pump", dz, pump_sections, overlaps["pump"], Power_pump_forward)[0]
    forward[forward < 0] = 0
    ase, emitted = Power_ASE_forward, _EMPTY.copy()
    if _true(gain["include_ASE"]):
        ase, emitted, _ = power(
            "ASE", dz, sections, overlaps["signal"], Power_ASE_forward, E_photon
        )
        ase[ase < 0] = 0
        ase, emitted = _trim(ase), _trim(emitted)

    field_input = None
    if sim["step_method"] != "RK4IP":
        parts = (signal,) if scalar else _polarisations(signal, 1)
        field_input = np.stack(
            [np.transpose(part, (1, 0, 2))[None, None, :, None] for part in parts],
            axis=6,
        )
    G = power("signal", dz, sections, overlaps["signal"], Am=field_input)[2]
    if G.shape[6] == 2:
        G = _interleave(G[:, :, :, :, :, :, :1], G[:, :, :, :, :, :, 1:])
    G = _trim(np.transpose(G[0, 0, :, 0, :, :, 0, 0], (1, 0, 2)))

    backward = power(
        "pump", -dz, pump_sections, overlaps["pump"], Power_pump_backward
    )[0]
    backward[backward < 0] = 0
    return _trim(forward), _trim(backward), ase, emitted, G, N


def _co_or_both(
    sim, gain_rate_eqn, N0, Aw, Power_pump_forward, Power_pump_backward,
    dummy_var, Omega, dt,
):
    """Gain of one adaptive step: pumps, gain and populations, without ASE."""

    if _number(gain_rate_eqn["counterpump_power"]) == 0:
        forward, _, _, G, N = solve_gain_rate_eqn(
            "forward", sim, gain_rate_eqn, N0, Aw, dummy_var, Power_pump_forward,
            dummy_var, dummy_var, dummy_var, Omega, dt, False,
        )
        return forward, 0.0, G, N
    forward, backward, _, _, G, N = solve_gain_rate_eqn_linear_oscillator(
        sim, gain_rate_eqn, N0, Aw, dummy_var, Power_pump_forward,
        Power_pump_backward, dummy_var, dummy_var, Omega, dt,
    )
    return forward, backward, G, N


def stepping_RK4IP_rategain_adaptive(
    A0w, N0, dt, sim, gain_rate_eqn, SK_info, SRa_info, SRb_info, haw, hbw,
    At_noise, n2_prefactor, Omega, D_op, Power_pump_forward,
    Power_pump_backward, a5_1, dummy_var,
):
    """Take one adaptive RK4IP step; the gain is frozen at its input."""

    _reject_gpu(sim)
    with np.errstate(all="ignore"):
        forward, backward, G, N = _co_or_both(
            sim, gain_rate_eqn, N0, A0w, Power_pump_forward,
            Power_pump_backward, dummy_var, Omega, dt,
        )
        phase = np.exp(D_op * sim["dz"] / 2 + _half_gain(G))
        A1w, a5, opt_dz, success = _rk4ip_step(
            A0w, phase, sim, n2_prefactor, SK_info, SRa_info, SRb_info, haw,
            hbw, At_noise, a5_1,
        )
    return A1w, a5, forward, backward, opt_dz, success, N


def stepping_RK4IP_rategain(
    A0w, A0_backward, Power_pump_forward, Power_pump_backward,
    Power_ASE_forward, Power_ASE_backward, N0, dt, sim, n2_prefactor, SK_info,
    SRa_info, SRb_info, Omega, D, haw, hbw, At_noise, gain_rate_eqn,
    first_backward_before_iterations,
):
    """Take one RK4IP step of imposed length, spontaneous emission included."""

    _reject_gpu(sim)
    num_modes = A0w.shape[1]
    dz = sim["dz"]

    def dAdz(Aw):
        return product(n2_prefactor, _ifft(
            _nonlinear(
                _fft(Aw) + At_noise, sim, SK_info, SRa_info, SRb_info, haw,
                hbw, num_modes,
            )
        ))

    with np.errstate(all="ignore"):
        pump, ase, Power_SE, G, N = solve_gain_rate_eqn(
            "forward", sim, gain_rate_eqn, N0, A0w, A0_backward,
            Power_pump_forward, Power_pump_backward, Power_ASE_forward,
            Power_ASE_backward, Omega, dt, first_backward_before_iterations,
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
    return A1w, pump, ase, N


def _mpa_iterations(
    A0w, sim, SK_info, SRa_info, SRb_info, haw, hbw, At_noise, n2_prefactor,
    D, small_dz, gain, adaptive,
):
    """Iterate psi to convergence; ``gain(Aw)`` returns g*A*dz on every plane.

    The adaptive step judges convergence on psi integrated with every second
    plane, the other one on the last plane of psi itself.
    """

    parameters = sim["MPA"]
    extent = int(_number(parameters["M"]))
    maximum = _number(parameters["n_tot_max"])
    minimum = _number(parameters["n_tot_min"])
    tolerance = _number(parameters["tol"])
    coefficients = np.asarray(parameters["coeff"])
    num_modes = A0w.shape[1]
    psi = np.repeat(
        np.asarray(A0w, dtype=complex)[:, :, np.newaxis], extent + 1, axis=2
    )
    current = psi[:, :, extent].copy()
    prefactor = np.asarray(n2_prefactor)[:, :, np.newaxis]

    for n_it in range(1, int(np.floor(maximum)) + 1):
        Aw = product(D["pos"], psi)
        At_wNoise = np.transpose(_fft(Aw), (0, 2, 1)) + At_noise
        gAwdz = gain(Aw)
        nonlinear = product(prefactor, np.transpose(
            _ifft(
                _nonlinear(
                    At_wNoise, sim, SK_info, SRa_info, SRb_info, haw, hbw,
                    num_modes,
                )
            ),
            (0, 2, 1),
        ))
        nonlinear = product(D["neg"], (small_dz * nonlinear + gAwdz))

        last = current
        for midx in range(extent):
            psi[:, :, midx + 1] = psi[:, :, 0] + total(
                nonlinear[:, :, : midx + 2] * coefficients[midx, :, : midx + 2],
                axis=2,
            )
        if adaptive:
            current = psi[:, :, 0] + 2 * total(
                nonlinear[:, :, 0::2]
                * coefficients[extent // 2 - 1, :, : extent // 2 + 1],
                axis=2,
            )
        else:
            current = psi[:, :, extent].copy()
        energy = total(power(current), axis=0)
        weight = energy / total(energy, axis=0)
        nrmse = np.sqrt(total(power(current - last), axis=0) / energy) * weight
        nrmse[np.isnan(nrmse)] = 0
        if total(nrmse, axis=0) < tolerance and n_it >= minimum:
            break
        if n_it == maximum:
            raise _SteppingError(
                "Error in GMMNLSE_MPA_step: The step did not converge after "
                f"{int(maximum)} iterations, aborting."
            )
    return psi[:, :, extent], current, energy, weight


def stepping_MPA_rategain_adaptive(
    A0w, N0, dt, sim, gain_rate_eqn, SK_info, SRa_info, SRb_info, haw, hbw,
    At_noise, n2_prefactor, Omega, D_op, Power_pump_forward,
    Power_pump_backward, dummy_a5_1, dummy_var,
):
    """Take one adaptive MPA step with mode-resolved rate-equation gain."""

    _reject_gpu(sim)
    extent = int(_number(sim["MPA"]["M"]))
    dz = sim["dz"]
    small_dz = dz / extent
    sim = {**sim, "small_dz": small_dz}
    state = {"forward": Power_pump_forward, "backward": Power_pump_backward}

    def gain(Aw):
        # The pump of every plane is the start of the next inner iteration.
        state["forward"], state["backward"], G, state["N"] = _co_or_both(
            sim, gain_rate_eqn, N0, Aw, state["forward"], state["backward"],
            dummy_var, Omega, dt,
        )
        return G

    with np.errstate(all="ignore"):
        plane = np.arange(extent + 1, dtype=float).reshape(1, 1, -1)
        Dz = (D_op * small_dz)[:, :, np.newaxis] * plane
        D = {"pos": np.exp(Dz), "neg": np.exp(-Dz)}
        full, half, energy, weight = _mpa_iterations(
            A0w, sim, SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
            n2_prefactor, D, small_dz, gain, True,
        )
        A1w = product(D["pos"][:, :, extent], full)
        err = np.sqrt(total(power(half - full), axis=0) / energy) * weight
        err[np.isnan(err)] = 0
        err = total(err, axis=0)
        threshold = _number(sim["adaptive_dz"]["threshold"])
        if np.isnan(err):
            opt_dz, success = 0.5 * dz, False
        else:
            opt_dz = max(0.5, min(2.0, 0.8 * (threshold / err) ** (1 / 3))) * dz
            success = bool(err < threshold)
    # The backward pump keeps all its planes, as in the source.
    return (
        A1w, dummy_a5_1, _last_plane(state["forward"]), state["backward"],
        opt_dz, success, _last_plane(state["N"]),
    )


def stepping_MPA_rategain(
    A0w, A0_backward, Power_pump_forward, Power_pump_backward,
    Power_ASE_forward, Power_ASE_backward, N0, dt, sim, n2_prefactor, SK_info,
    SRa_info, SRb_info, Omega, D, haw, hbw, At_noise, gain_rate_eqn,
    first_backward_before_iterations,
):
    """Take one MPA step of imposed length, spontaneous emission included."""

    _reject_gpu(sim)
    state = {"pump": Power_pump_forward, "ase": Power_ASE_forward}

    def gain(Aw):
        state["pump"], state["ase"], state["SE"], G, state["N"] = (
            solve_gain_rate_eqn(
                "forward", sim, gain_rate_eqn, N0, Aw, A0_backward,
                state["pump"], Power_pump_backward, state["ase"],
                Power_ASE_backward, Omega, dt, first_backward_before_iterations,
            )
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
        A1w, _last_plane(state["pump"]), _last_plane(state["ase"]),
        _last_plane(state["N"]),
    )


def pumpStepping_RK4IP_rategain_adaptive(
    sim, gain_rate_eqn, P0, p5_1, N0, Omega, dt, dummy_var
):
    """Take one adaptive step of the backward pump alone, without any field."""

    dz = sim["dz"]
    threshold = np.float64(_number(sim["adaptive_dz"]["threshold"]))
    P0 = np.float64(_number(P0))

    def dPdz(power):
        moved, _, N = solve_gain_rate_eqn(
            "backward", sim, gain_rate_eqn, N0, dummy_var, dummy_var, 0.0,
            power, dummy_var, dummy_var, Omega, dt, True,
        )
        return (np.float64(_number(moved)) - power) / dz, N

    with np.errstate(all="ignore"):
        if p5_1 is None or np.size(p5_1) == 0:
            p5_1 = dPdz(P0)[0]
        p1 = np.float64(_number(p5_1))
        p2 = dPdz(P0 + p1 * (dz / 2))[0]
        p3 = dPdz(P0 + p2 * (dz / 2))[0]
        p4 = dPdz(P0 + p3 * dz)[0]
        P1 = P0 + (p1 + 2 * p2 + 2 * p3) * (dz / 6) + p4 * (dz / 6)
        p5, N = dPdz(P1)
        err = np.abs((p4 - p5) * (dz / 10)) ** 2
        if np.isnan(err):
            return P1, p5, N, 0.5 * dz, False
        # A tenth of the threshold sets the next length, the whole one accepts.
        opt_dz = max(0.5, min(2.0, 0.8 * (threshold / 10 / err) ** (1 / 4))) * dz
        return P1, p5, N, opt_dz, bool(err < threshold)


__all__ = [
    "pumpStepping_RK4IP_rategain_adaptive",
    "solve_gain_rate_eqn_linear_oscillator",
    "stepping_MPA_rategain",
    "stepping_MPA_rategain_adaptive",
    "stepping_RK4IP_rategain",
    "stepping_RK4IP_rategain_adaptive",
]
