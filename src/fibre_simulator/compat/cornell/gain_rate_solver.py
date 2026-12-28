"""Literal port of Cornell MMTools' steady-state rate-equation step (CPU).

GPL-v3 lineage.  Contract: docs/contracts/cornell-population-gain.md.
Axes, always in this order: Nx, Ny, mode m, mode n, frequency, MPA plane,
polarisation, cross section (or energy level).  Returned arrays drop trailing
singleton axes beyond the second, as MATLAB does.
"""

from __future__ import annotations

import numpy as np

from .gain_medium import _silent
from .trust_region import myTrustRegion

_H_PUMP = 6.62607004e-34
_H_SIGNAL = 6.62607015e-34
_C = 299792458
_EMPTY = np.zeros((0, 0))


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _number(value):
    """A NumPy scalar: unlike Python's, it divides by zero as MATLAB does."""

    return np.float64(np.asarray(value).item())


def _eight(value):
    """View an array with the eight native axes, implicit singletons included."""

    array = np.asarray(value)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    return array.reshape(array.shape + (1,) * (8 - array.ndim))


def _trim(array):
    """Drop trailing singleton axes, down to two."""

    size = array.ndim
    while size > 2 and array.shape[size - 1] == 1:
        size -= 1
    return array.reshape(array.shape[:size])


def _polarisations(array, axis):
    """Split interleaved polarised columns: ``1:2:end-1`` then ``2:2:end``."""

    count = array.shape[axis]
    first = [slice(None)] * array.ndim
    second = [slice(None)] * array.ndim
    first[axis] = slice(0, count - 1, 2)
    second[axis] = slice(1, None, 2)
    return array[tuple(first)], array[tuple(second)]


def _interleave(first, second):
    """Put two polarisation arrays back into alternating columns (axis 2)."""

    stacked = np.stack((first, second), axis=3)
    shape = list(first.shape)
    shape[2] *= 2
    return stacked.reshape(shape)


def _outer(field):
    """A_m conj(A_n), as (1, 1, m, n, frequency, plane).

    Written on the two parts: NumPy fuses a complex product, Octave does not, and
    the trust region stops on the last bits of the rates.
    """

    ordered = np.transpose(field, (1, 0, 2))
    one, two = ordered[None, None, :, None], ordered[None, None, None, :]
    result = np.empty(np.broadcast_shapes(one.shape, two.shape), dtype=complex)
    result.real = one.real * two.real + one.imag * two.imag
    result.imag = one.imag * two.real - one.real * two.imag
    return result


def _running_sum(array, axis):
    """Add the terms one after the other, as Octave; ``np.sum`` pairs them."""

    if array.shape[axis] == 0:
        return np.sum(array, axis=axis, keepdims=True)
    return np.take(np.cumsum(array, axis=axis), [-1], axis=axis)


def _rates(
    sim, gain, N_total, E_photon, overlap_factor, cross_sections_pump,
    cross_sections, Power_pump_forward, Power_pump_backward, Pdf_ASE_forward,
    Pdf_ASE_backward, AmAn, first_backward_before_iterations,
):
    """Pump and signal-plus-ASE rates in 1/s, shared by both native solvers."""

    sections = _eight(cross_sections_pump)
    pump_overlap = _eight(overlap_factor["pump"])
    wavelength = _number(gain["pump_wavelength"]) * 1e-9
    direction = gain["pump_direction"]
    forward = _eight(Power_pump_forward)
    shape = np.asarray(N_total).reshape(-1, 1).shape if np.ndim(N_total) < 2 else (
        np.shape(N_total)
    )
    zeros = np.zeros((*shape, *forward.shape[2:7], sections.shape[7]))
    R_forward = R_backward = zeros
    if direction in ("co", "bi"):
        R_forward = pump_overlap * sections * forward / _H_PUMP * wavelength / _C
    if direction in ("counter", "bi"):
        R_backward = (
            pump_overlap * sections * _eight(Power_pump_backward)
            / _H_PUMP * wavelength / _C
        )
    R_pump = R_forward + R_backward

    if _true(gain["include_ASE"]):
        ahead, behind = _eight(Pdf_ASE_forward), _eight(Pdf_ASE_backward)
        if _true(sim["scalar"]):
            Power_ASE = ahead + behind
        else:
            ahead, behind = _polarisations(ahead, 2), _polarisations(behind, 2)
            Power_ASE = ahead[0] + ahead[1] + behind[0] + behind[1]
        AmAn = AmAn.copy()
        mode = np.arange(AmAn.shape[2])
        # Broadcast from one plane to all of them on a first MPA iteration.
        added = np.broadcast_to(
            Power_ASE[0, 0, :, 0, :, :, 0, 0],
            (mode.size, *AmAn.shape[4:]),
        )
        if first_backward_before_iterations:
            AmAn[0, 0, mode, mode] = added
        else:
            AmAn[0, 0, mode, mode] += added

    integral = _running_sum(
        _eight(AmAn) * (_eight(cross_sections) / _eight(E_photon)), 4
    )
    R_ASE_signal = np.real(_running_sum(
        _running_sum(integral * _eight(overlap_factor["signal"]), 2), 3
    ))
    return R_pump, R_ASE_signal


def _solve_N(
    sim, gain_rate_eqn, N, N_total, E_photon, diag_idx, overlap_factor,
    cross_sections_pump, cross_sections, Power_pump_forward, Power_pump_backward,
    Pdf_ASE_forward, Pdf_ASE_backward, AmAn, first_backward_before_iterations,
):
    """Steady-state populations; ``diag_idx`` is unused (NumPy indexes modes)."""

    R_pump, R_ASE_signal = _rates(
        sim, gain_rate_eqn, N_total, E_photon, overlap_factor,
        cross_sections_pump, cross_sections, Power_pump_forward,
        Power_pump_backward, Pdf_ASE_forward, Pdf_ASE_backward, AmAn,
        first_backward_before_iterations,
    )
    equations = gain_rate_eqn["N"]["eqn"]
    if len(gain_rate_eqn["energy_levels"]) == 2:
        absorbed = R_pump[..., :1] + R_ASE_signal[..., :1]
        emitted = R_pump[..., 1:2] + R_ASE_signal[..., 1:2]
        return _trim(
            _eight(N_total) * absorbed
            / (absorbed + emitted + 1 / _number(equations["tau"]))
        )

    R = (R_pump + R_ASE_signal)[None, None]
    total = _eight(N_total)[:, :, 0, 0, 0, 0, 0, 0][None, None]
    # (Nx, Ny, 1, 1, 1, plane, 1, level) to (level, 1, Nx, Ny, 1, 1, 1, plane)
    start = np.transpose(_eight(N)[None], (8, 0, 1, 2, 3, 4, 5, 6, 7))[..., 0]
    ss = equations["ss"]
    parameters = (total, equations["Arad"], equations["Gammai"], equations["kijkl"], R)
    solution = myTrustRegion(
        lambda x: ss["F"](x, *parameters), lambda x: ss["J"](x, *parameters),
        start, 10, 1e-4, R.shape[7], total, False,
    )
    return _trim(np.moveaxis(solution, (0, 1), (7, 6)))


def _calc_Pnext(P0, fz, num_spatial_modes):
    if fz.shape[5] == 1:
        Pnext = P0 + fz
    else:
        # Trapezoidal rule from the first plane to each of the others.
        fz = fz.copy()
        fz[:, :, :, :, :, :1] = fz[:, :, :, :, :, :1] / 2
        start = P0[:, :, :, :, :, :1]
        steps = start + np.cumsum(fz[:, :, :, :, :, :-1], axis=5) + (
            fz[:, :, :, :, :, 1:] / 2
        )
        Pnext = np.concatenate(
            (np.broadcast_to(start, (*steps.shape[:5], 1, *steps.shape[6:])), steps),
            axis=5,
        )
    if P0.shape[6] == 2:
        Pnext = _interleave(Pnext[:, :, :, :, :, :, :1], Pnext[:, :, :, :, :, :, 1:])
    return Pnext


def _solve_Power(
    field_type, isscalar, dz, dx, A_core, num_spatial_modes,
    sponASE_spatial_modes, overlap_factor, cross_sections, N, N_total, P0,
    E_photon, cs, Am, GammaN, FmFnN, num_levels, plusminus, N_idx,
):
    """Return next power, spontaneous power and signal gain, ``None`` if absent.

    ``dz`` is in um.  Both native branches reduce to one gain per length: two
    levels as total*N1 - absorption*N_total, more levels as a signed sum.  The
    products are taken in the order of the source, for the sake of the last bits.
    """

    sections = _eight(cross_sections)
    N, N_total = _eight(N), _eight(N_total)
    overlap = _eight(overlap_factor)
    two_levels = num_levels == 2
    single = np.size(dx) == 0
    if field_type == "ASE":
        # A scalar field is still saturated by two polarisations of noise.
        polarisations = 2 if _true(isscalar) else 1
        photon = (
            polarisations * _eight(E_photon) * 1e12
            * _number(sponASE_spatial_modes) * abs(_number(cs))
        )
    if single:
        # The transverse integral is already in this factor: it comes last.
        overlap = overlap * A_core

        def integral(values):
            return values

        total_integral = N_total
    else:
        if field_type == "ASE":
            # |F_m|^2, real, stored among complex F_m conj(F_n) products.
            mode = np.arange(int(num_spatial_modes))
            overlap = np.real(overlap[:, :, mode, mode][:, :, :, None])

        def integral(values):
            surface = _running_sum(_running_sum(overlap * values, 0), 1)
            return surface * dx**2

        if two_levels:
            total_integral = _eight(GammaN if field_type == "pump" else FmFnN)
            if field_type == "ASE":
                total_integral = np.real(
                    total_integral[:, :, mode, mode][:, :, :, None]
                )

    if two_levels:
        excited = integral(N)
        both, absorbed = _running_sum(sections, 7), sections[..., :1]
        net = both * excited - absorbed * total_integral
        emission = sections[..., 1:2] * excited
    else:
        signs = _eight(plusminus)
        index = np.asarray(N_idx, dtype=int).reshape(-1) - 1
        # The ground state is what the solved levels leave of the total.
        levels = np.concatenate(
            (N_total - _running_sum(N, 7), N), axis=7
        )[..., index]
        weighted = signs * sections * integral(levels)
        net = _running_sum(weighted, 7)
        spontaneous = signs.reshape(-1) > 0
        emission = _running_sum(weighted[..., spontaneous], 7)

    if field_type == "signal":
        if single:
            factor = 1 + overlap * net * dz
            factor[factor < 0] = 0
            return None, None, np.sqrt(factor)
        # Field increment along one plane spacing, summed over the modes m.
        gained = _running_sum(dz / 2 * net * _eight(Am), 2)
        if np.iscomplexobj(gained) and not np.any(gained.imag):
            gained = gained.real  # MATLAB drops null imaginary parts
        return None, None, np.swapaxes(gained, 2, 3)
    P0 = _eight(P0)
    if field_type == "pump":
        gained = overlap * net * P0 * dz if single else net * P0 * dz
        return _calc_Pnext(P0, gained, num_spatial_modes), None, None
    if not single and not _true(isscalar):
        P0 = np.concatenate(_polarisations(P0, 2), axis=6)
    if not single:
        spontaneous_power = emission * photon * dz
        if two_levels:
            net_power = both * excited * P0 - total_integral * absorbed * P0
        else:
            net_power = net * P0
        fz = net_power * dz + spontaneous_power
    elif two_levels:
        spontaneous_power = overlap * sections[..., 1:2] * N * photon * dz
        fz = (
            overlap * (both * N * P0 - absorbed * N_total * P0) * dz
            + spontaneous_power
        )
    else:
        spontaneous_power = overlap * emission * photon * dz
        fz = overlap * net * P0 * dz + spontaneous_power
    return (
        _calc_Pnext(P0, fz, num_spatial_modes),
        _calc_Pnext(np.zeros(P0.shape), spontaneous_power, num_spatial_modes),
        None,
    )


def solve_gain_rate_eqn_helpers():
    """Return the source's two solvers under their native names."""

    return {"solve_N": _solve_N, "solve_Power": _solve_Power}


@_silent
def solve_gain_rate_eqn(
    direction, sim, gain_rate_eqn, N, signal_fields, signal_fields_backward,
    Power_pump_forward, Power_pump_backward, Power_ASE_forward,
    Power_ASE_backward, Omega, dt, first_backward_before_iterations,
):
    """Advance pump and ASE by one step and return the signal gain.

    ``forward``: pump, ASE, spontaneous emission, gain and populations.
    ``backward``: pump, ASE and populations.
    """

    if direction not in ("forward", "backward"):
        raise UnboundLocalError(f"output is undefined for direction {direction!r}")
    if _true(sim["gpu_yes"]):
        raise NotImplementedError("CUDA execution is outside this port")
    gain = gain_rate_eqn
    dt = _number(dt)
    omega = np.asarray(Omega, dtype=float).reshape(-1)
    points = omega.size
    time_window = points * (dt * 1e-12)
    df = 1 / (points * dt)
    hbar = _H_SIGNAL / (2 * np.pi)
    E_photon = (hbar * 1e12) * (omega + 2 * np.pi * _number(sim["f0"]))
    E_photon = E_photon.reshape(1, 1, 1, 1, -1)

    signal = np.asarray(signal_fields)
    signal = signal.reshape(signal.shape + (1,) * (3 - signal.ndim))
    behind = np.asarray(signal_fields_backward)
    behind = behind.reshape(behind.shape + (1,) * (3 - behind.ndim))
    planes = signal.shape[2]
    scalar = _true(sim["scalar"])
    spatial_modes = signal.shape[1] if scalar else signal.shape[1] // 2
    to_watt = np.sqrt(time_window / _number(gain["t_rep"]))
    first = _true(first_backward_before_iterations)
    if first:
        AmAn = np.zeros((1, 1, spatial_modes, spatial_modes, points, planes))
    else:
        def tensor(field):
            field = field * to_watt
            if scalar:
                return _outer(field)
            one, two = _polarisations(field, 1)
            return _outer(one) + _outer(two)

        AmAn = tensor(signal)
        if behind.size != 1:
            AmAn = AmAn + tensor(behind)

    N = _solve_N(
        sim, gain, N, gain["N_total"], E_photon, None, gain["overlap_factor"],
        gain["cross_sections_pump"], gain["cross_sections"], Power_pump_forward,
        Power_pump_backward, np.asarray(Power_ASE_forward) * df,
        np.asarray(Power_ASE_backward) * df, AmAn, first,
    )

    if sim["step_method"] == "RK4IP":
        dx, core_area = _EMPTY, np.pi * (_number(gain["core_diameter"]) / 2) ** 2
        dz = _number(sim["dz"])
    else:
        dx, core_area = _number(gain["mode_profile_dx"]), None
        # Only pump and ASE travel backward: they take the whole step at once.
        dz = _number(sim["small_dz"] if direction == "forward" else sim["dz"])

    def power(field_type, sections, overlap, P0=None, photon=None, Am=None):
        return _solve_Power(
            field_type, scalar, dz * 1e6, dx, core_area, spatial_modes,
            gain["sponASE_spatial_modes"], overlap, sections, N, gain["N_total"],
            P0, photon, sim["cs"]["cs"], Am, gain["GammaN"], gain["FmFnN"],
            len(gain["energy_levels"]), gain["plusminus"], gain["N_idx"],
        )

    pump_sections, sections = gain["cross_sections_pump"], gain["cross_sections"]
    overlaps = gain["overlap_factor"]
    forward = direction == "forward"
    pump = power(
        "pump", pump_sections, overlaps["pump"],
        Power_pump_forward if forward else Power_pump_backward,
    )[0]
    pump[pump < 0] = 0
    ase = Power_ASE_forward if forward else Power_ASE_backward
    emitted = _EMPTY.copy()
    if _true(gain["include_ASE"]):
        ase, emitted, _ = power("ASE", sections, overlaps["signal"], ase, E_photon)
        ase[ase < 0] = 0
        ase, emitted = _trim(ase), _trim(emitted)
    if not forward:
        return _trim(pump), ase, N

    field_input = None
    if sim["step_method"] != "RK4IP":
        parts = (signal,) if scalar else _polarisations(signal, 1)
        field_input = np.stack(
            [np.transpose(part, (1, 0, 2))[None, None, :, None] for part in parts],
            axis=6,
        )
    G = power("signal", sections, overlaps["signal"], Am=field_input)[2]
    if G.shape[6] == 2:
        G = _interleave(G[:, :, :, :, :, :, :1], G[:, :, :, :, :, :, 1:])
    G = _trim(np.transpose(G[0, 0, :, 0, :, :, 0, 0], (1, 0, 2)))
    return _trim(pump), ase, emitted, G, N


__all__ = ["solve_gain_rate_eqn", "solve_gain_rate_eqn_helpers"]
