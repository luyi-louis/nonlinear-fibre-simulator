"""Port of Cornell MMTools' fixed-step MPA chain with random mode coupling.

GPL-v3 lineage.  Contract: docs/contracts/cornell-rmc-propagation.md.
The original runs on a GPU only; this port computes the page-wise matrix
product itself.  Input shot noise comes from the ``rand`` callable given by the
caller: it receives a shape and returns uniform numbers.
"""

from __future__ import annotations

import time

import numpy as np

from .algorithm_gain import (
    betas_expansion_including_polarization_modes,
    check_nummodes,
    gaussian_gain,
)
from .algorithm_primitives import MPA_AM_coeff, create_damped_freq_window
from .dispersion import calc_D_op
from .matrix_exponentials import myexpm_
from .propagation import (
    _PropagationError,
    _center,
    _drop_zero_imaginary,
    _n2_prefactor,
    _number,
    _pages,
    _struct,
    _true,
)
from .raman import Raman_model
from ._step_arithmetic import power as _power, product as _product, total as _total
from .srsk import calc_SRSK
from .stepping import _fft, _ifft, _nonlinear, _saturated_gain, _SteppingError


def _page_product(operator, field):
    """Apply one (modes, modes) operator per plane to (N, modes, planes)."""

    # One term after another, as the source's kernel does.
    terms = _product(operator[np.newaxis], field[:, np.newaxis])
    return _total(terms, axis=2)


def add_D_and_rmc(use_pos, D, rmc_D, A0, N, num_modes, M):
    """Apply exp(D) then exp(rmc) forwards; undo them in reverse order."""

    planes = slice(-int(M), None)
    field = np.asarray(A0).reshape((int(N), int(num_modes), int(M)))
    if use_pos:
        return _page_product(
            rmc_D["pos"][:, :, planes], _product(D["pos"][:, :, planes], field)
        )
    return _product(D["neg"][:, :, planes], _page_product(
        rmc_D["neg"][:, :, planes], field
    ))


def _mpa_rmc_step(
    A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D, rmc_D, haw,
    hbw, gain,
):
    """Iterate one constant Adams-Moulton MPA step to convergence."""

    if _true(sim["gpu_yes"]):
        raise NotImplementedError(
            "Cornell CUDA stepping kernels are outside the CPU profile"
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
    Nt, num_modes = A0w.shape
    planes = extent + 1

    psi = np.repeat(
        np.asarray(A0w, dtype=complex)[:, :, np.newaxis], planes, axis=2
    )
    half = psi[:, :, extent].copy()
    for n_it in range(1, int(np.floor(maximum)) + 1):
        Aw = add_D_and_rmc(True, D, rmc_D, psi, Nt, num_modes, planes)
        At = np.transpose(_fft(Aw), (0, 2, 1))
        nonlinear = _product(np.asarray(n2_prefactor)[:, :, np.newaxis], _ifft(
            _nonlinear(
                At, sim, SK_info, SRa_info, SRb_info, haw, hbw, num_modes
            )
        ))
        if gain is not None:
            if planes != num_modes:
                raise _SteppingError(
                    "nonconformant arguments: Cornell's gain exchanges "
                    f"{planes} planes and {num_modes} modes"
                )
            # The source permutes Aw although it is already in the right
            # order: planes are taken for modes.  Kept as it is.
            nonlinear = nonlinear + _saturated_gain(
                At, Aw, dt, sim, SRa_info, gain[0], gain[1], num_modes
            )
        nonlinear = add_D_and_rmc(
            False, D, rmc_D, small_dz * np.transpose(nonlinear, (0, 2, 1)),
            Nt, num_modes, planes,
        )

        last_half = half
        for midx in range(extent):
            psi[:, :, midx + 1] = psi[:, :, 0] + _total(
                nonlinear[:, :, : midx + 2]
                * coefficients[midx, :, : midx + 2],
                axis=2,
            )
        if extent % 2:
            raise _SteppingError(
                f"sim.MPA.coeff({extent / 2:g},_,_): subscripts must be "
                "integers; Cornell requires an even sim.MPA.M here"
            )
        half = psi[:, :, 0] + 2 * _total(
            nonlinear[:, :, 0::2]
            * coefficients[extent // 2 - 1, :, : extent // 2 + 1],
            axis=2,
        )
        energy = _total(_power(half), axis=0)
        weight = energy / _total(energy, axis=0)
        nrmse = (
            np.sqrt(_total(_power(half - last_half), axis=0) / energy)
            * weight
        )
        nrmse[np.isnan(nrmse)] = 0
        if _total(nrmse, axis=0) < tolerance and n_it >= minimum:
            break
        if n_it == maximum:
            raise _SteppingError(
                "Error in GMMNLSE_MPA_step: The step did not converge after "
                f"{int(maximum)} iterations, aborting."
            )
    return add_D_and_rmc(
        True, D, rmc_D, psi[:, :, extent], Nt, num_modes, 1
    )[:, :, 0]


def stepping_MPA_nogain_rmc(
    A0w, dummy_dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D, rmc_D,
    haw, hbw, dummy_G, dummy_saturation,
):
    """Take one MPA step with random mode coupling and no gain."""

    with np.errstate(all="ignore"):
        return _mpa_rmc_step(
            A0w, dummy_dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D,
            rmc_D, haw, hbw, None,
        )


def stepping_MPA_MMGaussianGain_rmc(
    A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D, rmc_D, haw,
    hbw, G, saturation_intensity,
):
    """Take one MPA step with Cornell's gain, planes and modes exchanged."""

    with np.errstate(all="ignore"):
        return _mpa_rmc_step(
            A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D, rmc_D,
            haw, hbw, (G, saturation_intensity),
        )


def SteppingCaller_rmc(
    sim, G, saturation_parameter, num_zPoints, save_points,
    num_zPoints_persave, initial_condition, n2_prefactor, SK_info, SRa_info,
    SRb_info, D, haw, hbw,
):
    """Run Cornell's constant-step loop and return fields and delays."""

    fields = _pages(initial_condition["fields"])[:, :, -1]
    dt = _number(initial_condition["dt"])
    Nt, num_modes = fields.shape
    save_points = int(_number(save_points))
    period = int(_number(num_zPoints_persave))
    centering = _true(sim["pulse_centering"])
    T_delay_out = np.zeros((save_points, 1))
    T_delay = 0.0

    with np.errstate(all="ignore"):
        if centering:
            TCenter = _center(fields, Nt)
            if not np.isnan(TCenter) and TCenter != 0:
                fields = np.roll(fields, -int(TCenter), axis=0)
                T_delay = TCenter * dt
        T_delay_out[0] = T_delay
        A_out = np.zeros((Nt, num_modes, save_points), dtype=complex)
        A_out[:, :, 0] = fields
        last_A = _ifft(fields)

        if _true(sim["progress_bar"]):
            if not isinstance(sim.get("progress_bar_name", ""), str):
                raise _PropagationError(
                    "SteppingCaller_rmc:ProgressBarNameError",
                    '"sim.progress_bar_name" should be a string.',
                )
            raise NotImplementedError(
                "Cornell's progress window is outside the computing profile; "
                'set "sim.progress_bar" to false'
            )

        step = {
            0: stepping_MPA_nogain_rmc, 1: stepping_MPA_MMGaussianGain_rmc,
        }[_number(sim["gain_model"])]
        for index in range(1, int(_number(num_zPoints))):
            last_A = step(
                last_A, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D,
                sim["rmc"]["D"][index - 1], haw, hbw, G, saturation_parameter,
            )
            if np.any(np.isnan(last_A)):
                raise _PropagationError(
                    "SteppingCaller_rmc:NaNError",
                    "NaN field encountered, aborting.\n"
                    "Reduce the step size or increase the temporal or "
                    "frequency window.",
                )
            if centering:
                in_time = _fft(last_A)
                TCenter = _center(in_time, Nt)
                if not np.isnan(TCenter) and TCenter != 0:
                    last_A = _ifft(np.roll(in_time, -int(TCenter), axis=0))
                    T_delay = T_delay + TCenter * dt
            if index % period == 0:
                A_out[:, :, index // period] = _fft(last_A)
                T_delay_out[index // period] = T_delay
    return _drop_zero_imaginary(A_out), T_delay_out


def _whole_count(total, part, message):
    """Cornell's commensurability check, one ulp tolerant, then rounding."""

    count = np.float64(total) / part
    ulp = np.spacing(abs(count))
    if (
        np.fmod(count, 1)
        and np.fmod(count + ulp, 1)
        and np.fmod(count - ulp, 1)
    ):
        raise _PropagationError(
            "GMMNLSE_propagate:SizeIncommemsurateError",
            f"{message[0]} is {part:f} m and {message[1]} is {total:f} m, "
            "which are not commensurate",
        )
    return int(np.floor(count + 0.5))


def _spectral_centre(fields, Omega):
    """Index, in FFT order, of the first bin reaching the mean frequency."""

    Nt = fields.shape[0]
    power = np.fft.fftshift(_power(_ifft(fields)), axes=0)
    spectrum = np.cumsum(power, axis=1)[:, -1]
    shifted = np.fft.fftshift(Omega[:, 0])
    # Running sums: a mean frequency lying on a bin is decided by rounding.
    centre = np.cumsum(shifted * spectrum)[-1] / np.cumsum(spectrum)[-1]
    reached = np.flatnonzero(shifted >= centre)
    if reached.size == 0:
        raise _PropagationError(
            None, "operator -: nonconformant arguments; the input field has "
            "no spectral centre",
        )
    return (reached[0] - Nt // 2) % Nt


def _coupling_operators(matrices, D_op, centre, z, num_modes, num_zSteps):
    """Put the central dispersion on the diagonals and exponentiate."""

    pages = np.asarray(matrices)
    pages = pages.reshape(pages.shape + (1,) * (3 - pages.ndim))
    if pages.shape[:2] != (num_modes, num_modes):
        raise ValueError(
            f"sim.rmc.matrices must be {num_modes}x{num_modes} per step"
        )
    if pages.shape[2] < num_zSteps:
        raise ValueError(
            "invalid resizing operation: sim.rmc.matrices has "
            f"{pages.shape[2]} pages for {num_zSteps} steps"
        )
    pages = pages.astype(np.result_type(pages, D_op))
    diagonal = np.arange(num_modes)
    pages[diagonal, diagonal, :num_zSteps] = D_op[centre, :, np.newaxis]
    exponent = pages[:, :, np.newaxis, :] * z[..., np.newaxis]
    forward = myexpm_(exponent, None, None, True, False, True)[0]
    backward = myexpm_(-exponent, None, None, True, False, True)[0]
    shape = exponent.shape
    forward, backward = forward.reshape(shape), backward.reshape(shape)
    return [
        {"pos": forward[..., step], "neg": backward[..., step]}
        for step in range(shape[3])
    ]


def _one_photon_per_bin(sim, Omega, Nt, dt, fields, rand):
    """Add Cornell's input shot noise with explicitly supplied phases."""

    hbar = 6.62607015e-34 / 2 / np.pi * 1e24
    intensity = hbar * (Omega + 2 * np.pi * _number(sim["f0"])) / (Nt * dt)
    amplitude = np.sqrt(np.where(intensity < 0, 0, intensity))
    phase = np.exp(1j * 2 * np.pi * rand((Nt, fields.shape[1])))
    return _fft(_ifft(fields) + amplitude * phase)


def GMMNLSE_propagate_without_adaptive_rmc(
    fiber, initial_condition, sim, gain_rate_eqn=None, *, rand
):
    """Propagate one field through random mode coupling, at constant step."""

    fiber = _struct(fiber, "fiber")
    initial_condition = _struct(initial_condition, "initial_condition")
    sim = _struct(sim, "sim")
    fields = _pages(initial_condition["fields"])[:, :, -1]
    sim["step_method"] = "MPA"
    # A fraction of a plane stops here, as in the source; int() would hide it.
    sim["MPA"]["coeff"] = MPA_AM_coeff(sim["MPA"]["M"])[:, np.newaxis, :]
    extent = int(_number(sim["MPA"]["M"]))
    if _true(sim["gpu_yes"]):
        raise _PropagationError(
            "GMMNLSE_propagate_without_adaptive_rmc:GPUError",
            'No GPU is detected. Please set "sim.gpu_yes=false".',
        )

    fiber_length = _number(fiber["L0"])
    if _number(sim["save_period"]) == 0:
        sim["save_period"] = fiber["L0"]
    save_period, dz = _number(sim["save_period"]), _number(sim["dz"])
    num_zSteps = _whole_count(
        fiber_length, dz, ("The large step size", "the fiber length")
    )
    num_zPoints_persave = _whole_count(
        save_period, dz, ("The large step size", "the save period")
    )
    num_saveSteps = _whole_count(
        fiber_length, save_period, ("The save period", "the fiber length")
    )
    check_nummodes(sim, fiber, fields)

    Nt, num_modes = fields.shape
    overlap = np.asarray(fiber["SR"])
    fiber["SR"] = overlap.reshape(overlap.shape + (1,) * (4 - overlap.ndim))
    num_spatial_modes = fiber["SR"].shape[0]
    fiber = betas_expansion_including_polarization_modes(sim, fiber, num_modes)
    dt = _number(initial_condition["dt"])
    Omega = (
        2
        * np.pi
        * np.fft.ifftshift(
            np.linspace(-np.floor(Nt / 2), np.floor((Nt - 1) / 2), Nt)
        )
        / (Nt * dt)
    ).reshape(-1, 1)
    D_op, sim = calc_D_op(fiber, sim, Nt, dt, Omega, fields)
    sim["damped_freq_window"] = create_damped_freq_window(Nt)

    if "n2" not in fiber or np.asarray(fiber["n2"]).size == 0:
        fiber["n2"] = 2.3e-20
    n2_prefactor = _n2_prefactor(fiber, sim, Omega)
    n2_prefactor = n2_prefactor * sim["damped_freq_window"]

    sim["small_dz"] = dz / extent
    with np.errstate(all="ignore"):
        centre = _spectral_centre(fields, Omega)
        z = sim["small_dz"] * np.arange(extent + 1, dtype=float).reshape(1, 1, -1)
        Dz = (D_op - D_op[centre, :])[:, :, np.newaxis] * z
        D = {"pos": np.exp(Dz), "neg": np.exp(-Dz)}
        sim["rmc"]["D"] = _coupling_operators(
            sim["rmc"].pop("matrices"), D_op, centre, z, num_modes, num_zSteps
        )

    if "material" not in fiber:
        fiber["material"] = "silica"
    fiber, haw, hbw = Raman_model(fiber, sim, Nt, dt)
    G, saturation_parameter = gaussian_gain(fiber, sim, Omega)
    SK_info, SRa_info, SRb_info = calc_SRSK(fiber, sim, num_spatial_modes)
    fields = _one_photon_per_bin(sim, Omega, Nt, dt, fields, rand)

    if _number(sim["gain_model"]) == 2:
        # Imported here: rmc_rate_gain itself uses this module.
        from .rmc_rate_gain import _coupled_amplifier

        return _coupled_amplifier(
            sim, gain_rate_eqn, num_zSteps, num_saveSteps, num_zPoints_persave,
            {**initial_condition, "fields": fields, "dt": dt}, n2_prefactor,
            SK_info, SRa_info, SRb_info, Omega, D, haw, hbw, rand=rand,
        )
    run_start = time.perf_counter()
    A_out, T_delay = SteppingCaller_rmc(
        sim, G, saturation_parameter, num_zSteps + 1, num_saveSteps + 1,
        num_zPoints_persave, {**initial_condition, "fields": fields, "dt": dt},
        n2_prefactor, SK_info, SRa_info, SRb_info, D, haw, hbw,
    )
    fulltime = time.perf_counter() - run_start
    return {
        "z": save_period * np.arange(num_saveSteps + 1.0).reshape(-1, 1),
        "fields": A_out,
        "dt": dt,
        "betas": np.array(sim["betas"], copy=True),
        "seconds": fulltime,
        "t_delay": T_delay,
    }


__all__ = [
    "GMMNLSE_propagate_without_adaptive_rmc",
    "SteppingCaller_rmc",
    "add_D_and_rmc",
    "stepping_MPA_MMGaussianGain_rmc",
    "stepping_MPA_nogain_rmc",
]
