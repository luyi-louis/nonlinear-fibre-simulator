"""Port of Cornell MMTools' coupled-mode amplifier with rate-equation gain.

GPL-v3 lineage.  Contract: docs/contracts/cornell-rmc-rate-gain.md.
Random mode coupling, constant MPA steps, one forward sweep: the source cannot
finish a backward sweep, so neither does this port.  ``rand`` is given by the
caller: it receives a shape and returns uniform numbers.
"""

from __future__ import annotations

import time

import numpy as np

from .gain_rate_solver import _trim, solve_gain_rate_eqn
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
    _SAVED,
    _centred_input,
    _format_g,
    _initial_planes,
    _ion_shape,
    _is_empty,
    _populations_out,
    _powers_out,
    _pump_direction,
    _reject_progress_bar,
    _store_populations,
)
from .rmc_propagation import add_D_and_rmc
from .stepping import _calc_total_energy, _fft, _ifft, _nonlinear, _SteppingError


def _last_plane(value):
    """``value(:,:,:,:,:,end,:,:)``: the last MPA plane, the axis kept."""

    array = np.asarray(value)
    return array if array.ndim < 6 else _trim(array[:, :, :, :, :, -1:])


def _one_spectrum_per_mode(ase, Nt, num_modes):
    """Whether forward ASE fills (1, 1, modes, 1, Nt); NumPy would broadcast it."""

    shape = np.shape(ase) + (1,) * 5
    return shape[2] == num_modes and shape[4] == Nt


def _add_spontaneous_emission(A1w, Power_SE, dt, rand):
    """Add one plane spacing of emission, in power, with random phases."""

    Nt, num_modes = A1w.shape
    emitted = np.asarray(Power_SE)
    emitted = emitted.reshape(emitted.shape + (1,) * (5 - emitted.ndim))
    dP_SE = emitted[0, 0, :, 0, :].T / (Nt * dt)
    return A1w + np.emath.sqrt(dP_SE) * np.exp(
        1j * 2 * np.pi * rand((Nt, num_modes))
    )


def stepping_MPA_rategain_rmc(
    A0w, A0_backward, Power_pump_forward, Power_pump_backward,
    Power_ASE_forward, Power_ASE_backward, N0, dt, sim, n2_prefactor, SK_info,
    SRa_info, SRb_info, Omega, D, rmc_D, haw, hbw, gain_rate_eqn,
    first_backward_before_iterations, *, rand,
):
    """Take one MPA step with coupled modes and rate-equation gain.

    Returns the field, the forward pump and ASE powers and the populations at
    the end of the step.
    """

    if _true(sim["gpu_yes"]):
        raise NotImplementedError(
            "Cornell CUDA stepping kernels are outside the CPU profile"
        )
    included = _true(gain_rate_eqn["include_ASE"])
    if included and _true(first_backward_before_iterations):
        raise _SteppingError(
            "nonconformant arguments: a first backward sweep cannot put one plane "
            "of ASE on every MPA plane"
        )
    parameters = sim["MPA"]
    extent = int(_number(parameters["M"]))
    if extent != _number(parameters["M"]):
        raise _SteppingError("sim.MPA.M must be a whole number of planes")
    maximum = _number(parameters["n_tot_max"])
    minimum = _number(parameters["n_tot_min"])
    tolerance = _number(parameters["tol"])
    coefficients = np.asarray(parameters["coeff"])
    small_dz = _number(sim["small_dz"])
    dt = _number(dt)
    A0w = np.asarray(A0w)
    Nt, num_modes = A0w.shape
    planes = extent + 1
    prefactor = np.asarray(n2_prefactor)[:, :, np.newaxis]
    pump, ase = Power_pump_forward, Power_ASE_forward

    psi = np.repeat(
        np.asarray(A0w, dtype=complex)[:, :, np.newaxis], planes, axis=2
    )
    with np.errstate(all="ignore"):
        for n_it in range(1, int(np.floor(maximum)) + 1):
            Aw = add_D_and_rmc(True, D, rmc_D, psi, Nt, num_modes, planes)
            if included and not _one_spectrum_per_mode(ase, Nt, num_modes):
                raise _SteppingError(
                    "nonconformant arguments: forward ASE needs one spectrum of "
                    "the field's length for every mode"
                )
            At = np.transpose(_fft(Aw), (0, 2, 1))
            # The powers of every plane start the next iteration; N0 does not
            # change within the step.
            pump, ase, Power_SE, gAwdz, N = solve_gain_rate_eqn(
                "forward", sim, gain_rate_eqn, N0, Aw, A0_backward, pump,
                Power_pump_backward, ase, Power_ASE_backward, Omega, dt,
                first_backward_before_iterations,
            )
            nonlinear = prefactor * np.transpose(
                _ifft(
                    _nonlinear(
                        At, sim, SK_info, SRa_info, SRb_info, haw, hbw,
                        num_modes,
                    )
                ),
                (0, 2, 1),
            )
            nonlinear = add_D_and_rmc(
                False, D, rmc_D, small_dz * nonlinear + gAwdz, Nt, num_modes,
                planes,
            )

            last = psi[:, :, extent].copy()
            for midx in range(extent):
                psi[:, :, midx + 1] = psi[:, :, 0] + np.sum(
                    nonlinear[:, :, : midx + 2]
                    * coefficients[midx, :, : midx + 2],
                    axis=2,
                )
            current = psi[:, :, extent]
            energy = np.sum(np.abs(current) ** 2, axis=0)
            weight = energy / np.sum(energy)
            nrmse = (
                np.sqrt(np.sum(np.abs(current - last) ** 2, axis=0) / energy)
                * weight
            )
            nrmse[np.isnan(nrmse)] = 0
            if np.sum(nrmse) < tolerance and n_it >= minimum:
                break
            if n_it == maximum:
                raise _SteppingError(
                    "Error in GMMNLSE_MPA_step: The step did not converge after "
                    f"{int(maximum)} iterations, aborting."
                )
        A1w = add_D_and_rmc(
            True, D, rmc_D, psi[:, :, extent], Nt, num_modes, 1
        )[:, :, 0]
        # MATLAB's any() ignores NaN: a diverged field draws no emission.
        if included and np.any(np.abs(A1w) > 0):
            A1w = _add_spontaneous_emission(A1w, _last_plane(Power_SE), dt, rand)
    return A1w, _last_plane(pump), _last_plane(ase), _last_plane(N)


def SteppingCaller_rategain_rmc(
    sim, gain_rate_eqn, num_zPoints, save_points, num_zPoints_persave,
    initial_condition, n2_prefactor, SK_info, SRa_info, SRb_info, Omega, D, haw,
    hbw, saved_data, *, rand,
):
    """Run Cornell's coupled amplifier: one forward sweep, or a stop.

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
    centering = _true(sim["pulse_centering"])
    levels = len(gain["energy_levels"]) - 1
    gain["pump_direction"] = _pump_direction(gain)
    start = {"fields": time_fields}
    if included:
        start["ASE"] = {
            way: _pages(initial_condition["Power"]["ASE"][way])[:, :, -1]
            for way in ("forward", "backward")
        }

    planes = _initial_planes("both", gain, Nt, num_modes, num_zPoints, start)
    first_iteration = True
    if _true(gain["reuse_data"]):
        first_iteration = _is_empty(saved_data)
        if not first_iteration:
            planes = {name: list(saved_data[name]) for name in _SAVED}

    def backward():
        _reject_progress_bar(
            sim, "SteppingCaller_rategain_rmc:ProgressBarNameError"
        )
        raise _PropagationError(
            None,
            "Cornell's coupled backward sweep calls solve_gain_rate_eqn without "
            "its populations and cannot run: counter-pumping needs saved planes, "
            "and counter-pumping or ASE needs max_iterations = 1",
        )

    def forward():
        T_delay_out = np.zeros((save_points, 1))
        T_delay = 0.0
        fields = time_fields
        if centering:
            fields, T_delay = _centred_input(fields, Nt, dt)
        T_delay_out[0] = T_delay
        planes.update(_initial_planes(
            "forward", gain, Nt, num_modes, num_zPoints,
            {**start, "fields": _ifft(fields)},
        ))
        N = np.zeros((*_ion_shape(gain), save_points, levels))
        _reject_progress_bar(
            sim, "SteppingCaller_rategain_rmc:ProgressBarNameError"
        )
        last_N = np.zeros((*_ion_shape(gain), 1, 1, 1, 1, 1, levels))
        last_A = planes["signal_fields"][0]
        pump = planes["Power_pump_forward"][0]
        ase = planes["Power_ASE_forward"][0]
        for plane in range(1, num_zPoints):
            behind = plane - 1
            field_backward = planes["signal_fields_backward"][behind]
            pump_backward = planes["Power_pump_backward"][behind]
            ase_backward = planes["Power_ASE_backward"][behind]
            last_A, pump, ase, last_N = stepping_MPA_rategain_rmc(
                last_A, field_backward, pump, pump_backward, ase, ase_backward,
                last_N, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info,
                Omega, D, sim["rmc"]["D"][behind], haw, hbw, gain, False,
                rand=rand,
            )
            if np.any(np.isnan(last_A)):
                raise _PropagationError(
                    "SteppingCaller_rategain_rmc:NaNError",
                    "NaN field encountered, aborting.\n"
                    "Reduce the step size or increase the temporal or "
                    "frequency window.",
                )
            planes["Power_pump_forward"][plane] = pump
            planes["Power_ASE_forward"][plane] = ase
            # Stored before the recentring below, as in the source.
            planes["signal_fields"][plane] = last_A
            if plane == num_zPoints - 1:
                last_N = solve_gain_rate_eqn(
                    "forward", sim, gain, last_N, last_A, field_backward, pump,
                    pump_backward, ase, ase_backward, Omega, dt, False,
                )[-1]
                _store_populations(N, -1, last_N)
                N = N / np.max(gain["N_total"])
            # Saved at every step, the last page but one escapes the division.
            if behind % persave == 0:
                _store_populations(N, behind // persave, last_N)
            if centering:
                in_time = _fft(last_A)
                TCenter = _center(in_time, Nt)
                if not np.isnan(TCenter) and TCenter != 0:
                    last_A = _ifft(np.roll(in_time, -int(TCenter), axis=0))
                    T_delay = T_delay + TCenter * dt
                if plane % persave == 0:
                    T_delay_out[plane // persave] = T_delay
        return T_delay_out, N

    with np.errstate(all="ignore"):
        co_pumped = gain["pump_direction"] == "co"
        if not co_pumped and first_iteration:
            backward()
        T_delay_out, N = forward()
        if not co_pumped or included:
            if _true(gain["verbose"]):
                energy = _calc_total_energy(planes["signal_fields"][-1], Nt, dt)
                print(
                    "Gain rate equation, iteration 1: pulse energy = "
                    f"{_format_g(energy)}(nJ)"
                )
                for name, plane in (("forward ", -1), ("backward", 0)):
                    if included:
                        way = f"Power_ASE_{name.strip()}"
                        power = np.sum(planes[way][plane]) / (Nt * dt)
                        print(
                            f"{'':33s}{name} ASE power = "
                            f"{_format_g(power * 1e3)}(mW)"
                        )
            if _number(gain["max_iterations"]) >= 2:
                backward()

        saved = slice(0, num_zPoints, persave)
        A_out = _fft(np.stack(planes["signal_fields"][saved], axis=2))

    def spectra(name):
        # From (1, 1, modes, 1, Nt) per plane to (Nt, modes, saves), in order.
        pages = [np.asarray(ase, dtype=float) for ase in planes[name][saved]]
        pages = [page.reshape(page.shape + (1,) * (5 - page.ndim)) for page in pages]
        return np.fft.fftshift(
            np.stack([page[0, 0, :, 0, :].T for page in pages], axis=2), axes=0
        )

    Power = {
        "pump": {
            way: _powers_out(planes[f"Power_pump_{way}"][saved])
            for way in ("forward", "backward")
        },
        "ASE": {
            way: spectra(f"Power_ASE_{way}") for way in ("forward", "backward")
        },
    }
    if _true(gain["reuse_data"]):
        saved_data = {name: planes[name] for name in _SAVED}
    return (
        _drop_zero_imaginary(A_out), T_delay_out, Power, _populations_out(N),
        saved_data,
    )


def _coupled_amplifier(
    sim, gain_rate_eqn, num_zSteps, num_saveSteps, num_zPoints_persave,
    initial_condition, *operators, rand,
):
    """End of the coupled entry routine when ``gain_model`` is 2."""

    start = dict(initial_condition)
    if _true(gain_rate_eqn["include_ASE"]):
        start["Power"] = {
            "ASE": {
                way: np.fft.ifftshift(
                    _pages(initial_condition["Power"]["ASE"][way])[:, :, -1],
                    axes=0,
                )
                for way in ("forward", "backward")
            }
        }
    saved_data = gain_rate_eqn["saved_data"]
    if _true(gain_rate_eqn["linear_oscillator"]) and not _is_empty(saved_data):
        raise _PropagationError(
            None, "Random mode coupling is not supported for linear oscillators yet."
        )
    # The source multiplies the tolerance of a first oscillator pass by ten; no
    # sweep that would read it can run.
    run_start = time.perf_counter()
    A_out, T_delay, Power, N, saved_data = SteppingCaller_rategain_rmc(
        sim, gain_rate_eqn, num_zSteps + 1, num_saveSteps + 1,
        num_zPoints_persave, start, *operators, saved_data, rand=rand,
    )
    fulltime = time.perf_counter() - run_start
    save_period = _number(sim["save_period"])
    foutput = {
        "z": save_period * np.arange(num_saveSteps + 1.0).reshape(-1, 1),
        "fields": A_out,
        "dt": _number(initial_condition["dt"]),
        "betas": np.array(sim["betas"], copy=True),
        "seconds": fulltime,
        "t_delay": T_delay,
        "Power": Power,
        "population": N,
    }
    if _true(gain_rate_eqn["reuse_data"]):
        foutput["saved_data"] = saved_data
    return foutput


__all__ = ["SteppingCaller_rategain_rmc", "stepping_MPA_rategain_rmc"]
