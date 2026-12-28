"""Literal CPU ports of Cornell MMTools' adaptive RK4IP and MPA steps.

GPL-v3 lineage.  Contract: docs/contracts/cornell-propagation-cpu.md.
"""

from __future__ import annotations

import numpy as np

from ._step_arithmetic import fft as _fft, ifft as _ifft
from ._step_arithmetic import power, product, total


class _SteppingError(ValueError):
    identifier = ""


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _is_empty(value):
    return value is None or np.asarray(value).size == 0


def _maximum(values):
    """MATLAB ``max`` over all elements: NaN is ignored unless it is alone."""

    return np.fmax.reduce(np.asarray(values).reshape(-1))


def _overlap_terms(info, name, num_modes):
    """List, for each first index, the native 0-based indices and weights."""

    indices = np.asarray(info["nonzero_midx1234s"]).astype(np.intp) - 1
    values = np.asarray(info[name]).reshape(-1)
    return [
        (
            indices[1:, indices[0] == midx1],
            values[indices[0] == midx1],
        )
        for midx1 in range(num_modes)
    ]


def _raman_terms(info, name, num_modes):
    """List the (3,4) pairs and, for each (1,2), their positions and weights."""

    pairs = np.asarray(info["nonzero_midx34s"]).astype(np.intp) - 1
    position = {}
    for index, pair in enumerate(zip(pairs[0].tolist(), pairs[1].tolist())):
        position.setdefault(pair, index)
    indices = np.asarray(info["nonzero_midx1234s"]).astype(np.intp) - 1
    values = np.asarray(info[name]).reshape(-1)
    terms = []
    for midx1 in range(num_modes):
        for midx2 in range(num_modes):
            chosen = np.flatnonzero(
                (indices[0] == midx1) & (indices[1] == midx2)
            )
            located = np.asarray(
                [
                    position[pair]
                    for pair in zip(
                        indices[2, chosen].tolist(), indices[3, chosen].tolist()
                    )
                ],
                dtype=np.intp,
            )
            terms.append((midx1, midx2, located, values[chosen]))
    return pairs, terms


def _kerr(field, info, num_modes):
    """Sum SK*A2*A3*conj(A4); the mode index is the last axis of ``field``."""

    kerr = np.zeros(field.shape[:-1] + (num_modes,), dtype=complex)
    for midx1, (others, weights) in enumerate(
        _overlap_terms(info, "SK", num_modes)
    ):
        pair = product(
            product(weights, field[..., others[0]]), field[..., others[1]]
        )
        kerr[..., midx1] = total(
            product(pair, np.conj(field[..., others[2]])), axis=-1
        )
    return kerr


def _raman(field, info, name, response, num_modes):
    """Convolve the partial Raman sums with one frequency-domain response."""

    pairs, terms = _raman_terms(info, name, num_modes)
    products = product(field[..., pairs[0]], np.conj(field[..., pairs[1]]))
    partial = np.zeros(
        field.shape[:-1] + (num_modes, num_modes), dtype=complex
    )
    for midx1, midx2, located, weights in terms:
        partial[..., midx1, midx2] = total(
            product(weights, products[..., located]), axis=-1
        )
    response = np.asarray(response).reshape(
        (-1,) + (1,) * (partial.ndim - 1)
    )
    return _fft(product(response, _ifft(partial)))


def _nonlinear(field, sim, SK_info, SRa_info, SRb_info, haw, hbw, num_modes):
    """Return Kerr plus isotropic and, when present, anisotropic Raman."""

    nonlinear = _kerr(field, SK_info, num_modes)
    if _true(sim["include_Raman"]):
        delayed = _raman(field, SRa_info, "SRa", haw, num_modes)
        if not _is_empty(hbw):
            delayed = delayed + _raman(
                field, SRb_info, "SRb", hbw, num_modes
            )
        nonlinear = nonlinear + total(
            product(delayed, field[..., np.newaxis, :]), axis=-1
        )
    return nonlinear


def _reject_gpu(sim):
    if _true(sim["gpu_yes"]):
        raise NotImplementedError(
            "Cornell CUDA stepping kernels are outside the CPU profile"
        )


def _rk4ip_step(
    A0w, phase, sim, n2_prefactor, SK_info, SRa_info, SRb_info, haw, hbw,
    At_noise, a5_1,
):
    """Advance one embedded RK4(3)IP step for a half-step operator ``phase``."""

    num_modes = A0w.shape[1]
    dz = sim["dz"]
    threshold = np.asarray(sim["adaptive_dz"]["threshold"]).item()

    def dAdz(Aw):
        At_wNoise = _fft(Aw) + At_noise
        return product(n2_prefactor, _ifft(
            _nonlinear(
                At_wNoise, sim, SK_info, SRa_info, SRb_info, haw, hbw,
                num_modes,
            )
        ))

    A_IP = product(phase, A0w)
    if _is_empty(a5_1):
        a5_1 = dAdz(A0w)
    a1 = product(phase, a5_1)
    a2 = dAdz(A_IP + a1 * (dz / 2))
    a3 = dAdz(A_IP + a2 * (dz / 2))
    a4 = dAdz(product(phase, A_IP + a3 * dz))
    A1w = product(phase, A_IP + (a1 + 2 * a2 + 2 * a3) * (dz / 6)) + a4 * (dz / 6)
    a5 = dAdz(A1w)

    err = total(power((a4 - a5) * (dz / 10)), axis=0)
    normA = total(power(A1w), axis=0)
    err = np.sqrt(err / normA)
    if np.all(normA == 0):
        return A1w, a5, 2 * dz, True
    err = _maximum(err[normA != 0])
    if np.isnan(err):
        return A1w, a5, 0.5 * dz, False
    opt_dz = max(0.5, min(2.0, 0.8 * (threshold / err) ** (1 / 4))) * dz
    return A1w, a5, opt_dz, bool(err < threshold)


def stepping_RK4IP_nogain_adaptive(
    A0w, dummy_dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw,
    hbw, At_noise, a5_1, dummy_G, dummy_saturation,
):
    """Take one adaptive RK4IP step without gain."""

    _reject_gpu(sim)
    with np.errstate(all="ignore"):
        phase = np.exp(D_op * sim["dz"] / 2)
        return _rk4ip_step(
            A0w, phase, sim, n2_prefactor, SK_info, SRa_info, SRb_info, haw,
            hbw, At_noise, a5_1,
        )


def _calc_total_energy(A, Nt, dt):
    """Sum the spectral energy, in nJ, half-weighting two central bins."""

    center = int(np.ceil(A.shape[0] / 2))
    A2 = power(A)
    whole = total(A2.reshape(-1, order="F"), axis=0)
    middle = total(total(A2[[center - 1, center], :], axis=0), axis=0)
    return (whole - middle / 2) * Nt * dt / 1e3


def stepping_RK4IP_SMGaussianGain_adaptive(
    A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw, hbw,
    At_noise, a5_1, G, saturation_energy,
):
    """Take one adaptive RK4IP step with total-energy-saturated gain."""

    _reject_gpu(sim)
    with np.errstate(all="ignore"):
        total_energy = _calc_total_energy(A0w, A0w.shape[0], dt)
        phase = np.exp(
            (D_op + G / (1 + total_energy / saturation_energy))
            * sim["dz"]
            / 2
        )
        return _rk4ip_step(
            A0w, phase, sim, n2_prefactor, SK_info, SRa_info, SRb_info, haw,
            hbw, At_noise, a5_1,
        )


def _saturated_gain(
    At, Aw, dt, sim, SRa_info, G, saturation_intensity, num_modes
):
    """Solve Cornell's multimode saturated-gain system on every plane.

    ``At`` and ``Aw`` have shape (Nt, M+1, num_modes), as does the result.
    ``G`` has shape (Nt, 1) or (Nt, num_modes): its columns are modes.
    """

    planes = At.shape[1]
    scalar = _true(sim["scalar"])
    polar = 1 if scalar else 2
    spatial = num_modes // polar
    split = np.stack(
        [At[:, :, first::polar] for first in range(polar)], axis=-1
    )
    Bmn = (
        dt
        / 1e12
        * np.sum(
            split[:, :, :, np.newaxis, :]
            * np.conj(split[:, :, np.newaxis, :, :]),
            axis=0,
        )
        / saturation_intensity
    )

    indices = np.asarray(SRa_info["nonzero_midx1234s"]).astype(np.intp) - 1
    weights = np.conj(np.asarray(SRa_info["SRa"]).reshape(-1))
    parity = indices % polar
    space = indices // polar
    transfer = np.zeros((planes, spatial, spatial, polar), dtype=complex)
    for side in range(polar):
        for midx2 in range(spatial):
            for midx1 in range(spatial):
                chosen = (
                    (parity[0] == side)
                    & (space[0] == midx1)
                    & (space[1] == midx2)
                )
                transfer[:, midx1, midx2, side] = np.sum(
                    weights[chosen]
                    * Bmn[
                        :, space[2, chosen], space[3, chosen], parity[2, chosen]
                    ],
                    axis=1,
                )
    # From here: (plane, polarisation, row, column) for the batched solve.
    transfer = np.transpose(transfer, (0, 3, 1, 2)) + np.eye(spatial)
    amplified = G[:, np.newaxis, :] * Aw
    right = np.stack(
        [amplified[:, :, first::polar] for first in range(polar)], axis=-1
    )
    solved = np.linalg.solve(transfer, np.transpose(right, (1, 3, 2, 0)))
    gain_term = np.zeros(Aw.shape, dtype=complex)
    for side in range(polar):
        gain_term[:, :, side::polar] = np.transpose(
            solved[:, side], (2, 0, 1)
        )
    return gain_term


def _mpa_step(
    A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw, hbw,
    At_noise, a5_1, gain,
):
    """Iterate Cornell's Adams-Moulton MPA step to convergence."""

    _reject_gpu(sim)
    dz = sim["dz"]
    parameters = sim["MPA"]
    extent = int(np.asarray(parameters["M"]).item())
    maximum = np.asarray(parameters["n_tot_max"]).item()
    minimum = np.asarray(parameters["n_tot_min"]).item()
    tolerance = np.asarray(parameters["tol"]).item()
    coefficients = np.asarray(parameters["coeff"])
    threshold = np.asarray(sim["adaptive_dz"]["threshold"]).item()
    small_dz = dz / extent
    num_modes = A0w.shape[1]

    with np.errstate(all="ignore"):
        plane = np.arange(extent + 1, dtype=float).reshape(1, 1, -1)
        Dz = (D_op * small_dz)[:, :, np.newaxis] * plane
        forward = np.exp(Dz)
        backward = np.exp(-Dz)
        psi = np.repeat(
            np.asarray(A0w, dtype=complex)[:, :, np.newaxis], extent + 1, axis=2
        )
        half = psi[:, :, extent].copy()
        prefactor = np.asarray(n2_prefactor)[:, :, np.newaxis]

        for n_it in range(1, int(np.floor(maximum)) + 1):
            Aw = np.transpose(product(forward, psi), (0, 2, 1))
            At = _fft(Aw)
            nonlinear = product(prefactor, _ifft(
                _nonlinear(
                    At + At_noise, sim, SK_info, SRa_info, SRb_info, haw, hbw,
                    num_modes,
                )
            ))
            if gain is not None:
                nonlinear = nonlinear + _saturated_gain(
                    At, Aw, dt, sim, SRa_info, gain[0], gain[1], num_modes
                )
            nonlinear = product(
                small_dz * backward, np.transpose(nonlinear, (0, 2, 1))
            )

            last_half = half
            for midx in range(extent):
                psi[:, :, midx + 1] = psi[:, :, 0] + total(
                    nonlinear[:, :, : midx + 2]
                    * coefficients[midx, :, : midx + 2],
                    axis=2,
                )
            half = psi[:, :, 0] + 2 * total(
                nonlinear[:, :, 0::2]
                * coefficients[extent // 2 - 1, :, : extent // 2 + 1],
                axis=2,
            )
            energy = total(power(half), axis=0)
            weight = energy / total(energy, axis=0)
            nrmse = (
                np.sqrt(total(power(half - last_half), axis=0) / energy) * weight
            )
            nrmse[np.isnan(nrmse)] = 0
            if total(nrmse, axis=0) < tolerance and n_it >= minimum:
                break
            if n_it == maximum:
                raise _SteppingError(
                    "Error in GMMNLSE_MPA_step: The step did not converge "
                    f"after {int(maximum)} iterations, aborting."
                )

        full = psi[:, :, extent]
        A1w = product(forward[:, :, extent], full)
        err = np.sqrt(total(power(half - full), axis=0) / energy) * weight
        err[np.isnan(err)] = 0
        err = total(err, axis=0)
        if np.isnan(err):
            return A1w, a5_1, 0.5 * dz, False
        opt_dz = max(0.5, min(2.0, 0.8 * (threshold / err) ** (1 / 3))) * dz
        return A1w, a5_1, opt_dz, bool(err < threshold)


def stepping_MPA_nogain_adaptive(
    A0w, dummy_dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw,
    hbw, At_noise, dummy_a5_1, dummy_G, dummy_saturation,
):
    """Take one adaptive MPA step without gain."""

    return _mpa_step(
        A0w, dummy_dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op,
        haw, hbw, At_noise, dummy_a5_1, None,
    )


def stepping_MPA_MMGaussianGain_adaptive(
    A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw, hbw,
    At_noise, dummy_a5_1, G, saturation_intensity,
):
    """Take one adaptive MPA step with mode-resolved saturated gain."""

    return _mpa_step(
        A0w, dt, sim, n2_prefactor, SK_info, SRa_info, SRb_info, D_op, haw,
        hbw, At_noise, dummy_a5_1, (G, saturation_intensity),
    )


__all__ = [
    "stepping_MPA_MMGaussianGain_adaptive",
    "stepping_MPA_nogain_adaptive",
    "stepping_RK4IP_SMGaussianGain_adaptive",
    "stepping_RK4IP_nogain_adaptive",
]
