"""Literal CPU orchestration of Cornell MMTools' adaptive propagation.

GPL-v3 lineage.  Contracts: docs/contracts/cornell-propagation-cpu.md and, for
``gain_model = 2``, docs/contracts/cornell-rate-gain-propagation.md.
CUDA and the progress window are explicit boundaries, never silent fallbacks.
Random mode coupling goes to rmc_propagation.py.
"""

from __future__ import annotations

from collections.abc import Mapping
import time

import numpy as np

from . import stepping
from .algorithm_gain import (
    betas_expansion_including_polarization_modes,
    check_nummodes,
    gaussian_gain,
)
from .algorithm_noise import shot_noise
from .algorithm_primitives import MPA_AM_coeff, create_damped_freq_window
from ._octave_elementwise import real_power
from ._step_arithmetic import fft, ifft, power
from .dispersion import calc_D_op
from .narrowband_scaledft import narrowband_scaledFT
from .raman import Raman_model
from .srsk import calc_SRSK


class _PropagationError(ValueError):
    def __init__(self, identifier, message):
        super().__init__(message)
        self.identifier = identifier


def _struct(value, name):
    """Copy one MATLAB-like struct; nested mappings are copied as well."""

    if not isinstance(value, Mapping):
        raise TypeError(f'"{name}" must be a structure mapping')
    return {
        key: dict(item) if isinstance(item, Mapping) else item
        for key, item in value.items()
    }


def _true(value):
    array = np.asarray(value)
    return array.size > 0 and bool(np.all(array))


def _number(value):
    return np.asarray(value).item()


def _pages(value):
    """View a field as (Nt, num_modes, saves), with implicit trailing ones."""

    array = np.asarray(value)
    if array.ndim < 2:
        array = array.reshape(-1, 1)
    if array.ndim == 2:
        array = array[:, :, np.newaxis]
    return array


def _drop_zero_imaginary(array):
    """Mirror Octave's narrowing of complex storage without imaginary part."""

    if np.iscomplexobj(array) and not np.any(array.imag):
        return array.real.copy()
    return array


def _running_sum(array):
    """Sum each column in order, then the column totals in order."""

    totals = np.cumsum(array, axis=0)[-1]
    return np.cumsum(totals)[-1]


def _center(field, Nt):
    """Return Cornell's thresholded temporal centroid, in samples."""

    profile = power(field)
    profile[profile < np.fmax.reduce(profile, axis=0) / 10] = 0
    samples = np.arange(
        -np.floor(Nt / 2), np.floor((Nt - 1) / 2) + 1
    ).reshape(-1, 1)
    # A centroid next to an integer is decided by rounding: keep the native
    # column-by-column running sums instead of NumPy's pairwise ones.
    return np.floor(
        _running_sum(samples * profile) / _running_sum(profile)
    )


def _n2_prefactor(fiber, sim, Omega):
    """``1i*fiber.n2*(Omega+2*pi*sim.f0)/c``: a matrix product in the source."""

    c = 2.99792458e-4
    n2, frequency = fiber["n2"], Omega + 2 * np.pi * _number(sim["f0"])
    if np.size(n2) == 1:
        return 1j * (n2 * frequency / c)
    n2 = np.atleast_2d(n2)
    if n2.shape[1:] != frequency.shape[:1]:
        raise ValueError(
            "operator *: nonconformant arguments: fiber.n2 of shape "
            f"{n2.shape} times {frequency.shape[0]} frequencies"
        )
    return 1j * (n2 @ frequency / c)


def _find_range_D(spectrum, D):
    """Return the propagation-constant spread weighted by sqrt(spectrum)."""

    nonzero_field = np.fmax.reduce(spectrum, axis=0) != 0
    if not np.any(nonzero_field):
        return None
    spectrum = spectrum / np.fmax.reduce(spectrum.reshape(-1))
    eff_D = D[:, nonzero_field] * real_power(spectrum[:, nonzero_field], 1 / 2)
    return np.fmax.reduce(eff_D.reshape(-1)) - np.fmin.reduce(
        eff_D.reshape(-1)
    )


def SteppingCaller_adaptive(
    sim, G, saturation_parameter, save_z, save_points, initial_condition,
    n2_prefactor, D_op, SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
):
    """Run Cornell's adaptive loop and return fields, z, dz and delays."""

    sim = _struct(sim, "sim")
    fields = _pages(initial_condition["fields"])[:, :, -1]
    dt = initial_condition["dt"]
    save_points = int(_number(save_points))
    save_z = np.array(save_z, dtype=float).reshape(-1, 1)
    Nt, num_modes = fields.shape
    centering = _true(sim["pulse_centering"])

    save_dz = np.zeros((save_points, 1))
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
        last_A = ifft(fields)

        if _true(sim["progress_bar"]):
            if not isinstance(sim.get("progress_bar_name", ""), str):
                raise _PropagationError(
                    "GMMNLSE_propagate:ProgressBarNameError",
                    '"sim.progress_bar_name" should be a string.',
                )
            raise NotImplementedError(
                "Cornell's progress window is outside the computing profile; "
                'set "sim.progress_bar" to false'
            )

        z = 0.0
        save_i = 1
        a5 = None
        if "max_dz" not in sim["adaptive_dz"]:
            sim["adaptive_dz"]["max_dz"] = _number(sim["save_period"]) / 10
        max_dz = _number(sim["adaptive_dz"]["max_dz"])
        sim["dz"] = min(1e-6, max_dz)
        save_dz[0] = sim["dz"]

        gain_model = _number(sim["gain_model"])
        if gain_model == 0:
            gain_str = "nogain"
        elif np.asarray(sim["midx"]).size == 1:
            gain_str = "SMGaussianGain"
        else:
            gain_str = "MMGaussianGain"
        step = getattr(
            stepping, f"stepping_{sim['step_method']}_{gain_str}_adaptive"
        )

        while z + np.spacing(z) < save_z[-1, 0]:
            previous_A = last_A
            previous_a5 = a5
            while True:
                last_A, a5, opt_dz, success = step(
                    last_A, dt, sim, n2_prefactor, SK_info, SRa_info,
                    SRb_info, D_op, haw, hbw, At_noise, a5, G,
                    saturation_parameter,
                )
                if success:
                    break
                if opt_dz < 1e-10:
                    raise _PropagationError(
                        "SteppingCaller_adaptive:adaptiveRK4IPError",
                        "Adaptive RK4IP continues to fail.\n"
                        "Check simulation parameters.",
                    )
                last_A = previous_A
                a5 = previous_a5
                sim["dz"] = opt_dz
            sim["last_dz"] = sim["dz"]

            if np.any(np.isnan(last_A)):
                raise _PropagationError(
                    "SteppingCaller_adaptive:NaNError",
                    "NaN field encountered, aborting.\n"
                    "Reduce the step size or increase the temporal or "
                    "frequency window.",
                )

            if centering:
                in_time = fft(last_A)
                TCenter = _center(in_time, Nt)
                if not np.isnan(TCenter) and TCenter != 0:
                    shift = -int(TCenter)
                    if a5 is not None:
                        a5 = ifft(np.roll(fft(a5), shift, axis=0))
                    last_A = ifft(np.roll(in_time, shift, axis=0))
                    # The frozen noise must travel with the pulse.
                    At_noise = np.roll(At_noise, shift, axis=0)
                    T_delay = T_delay + TCenter * dt

            z = z + sim["dz"]
            candidates = [opt_dz, save_z[-1, 0] - z, max_dz]
            eff_range_D = _find_range_D(power(last_A), np.imag(D_op))
            if eff_range_D is not None:
                min_beat_length = 2 * np.pi / eff_range_D
                if sim["step_method"] == "MPA":
                    candidates.append(
                        min_beat_length / 4 * _number(sim["MPA"]["M"])
                    )
                else:
                    candidates.append(min_beat_length / 4)
            sim["dz"] = np.fmin.reduce(np.asarray(candidates, dtype=float))

            if z >= save_z[save_i, 0] - np.spacing(z):
                save_dz[save_i] = sim["last_dz"]
                save_z[save_i] = z
                A_out[:, :, save_i] = fft(last_A)
                T_delay_out[save_i] = T_delay
                save_i = save_i + 1

    return _drop_zero_imaginary(A_out), save_z, save_dz, T_delay_out


def _save_count(fiber_length, save_period):
    """Apply Cornell's one-ulp-tolerant commensurability check."""

    count = np.float64(fiber_length) / save_period
    ulp = np.spacing(abs(count))
    if (
        np.fmod(count, 1)
        and np.fmod(count + ulp, 1)
        and np.fmod(count - ulp, 1)
    ):
        raise _PropagationError(
            "GMMNLSE_propagate:SizeIncommemsurateError",
            f"The save period is {save_period:f} m and the fiber length is "
            f"{fiber_length:f} m, which are not commensurate",
        )
    return int(np.floor(count + 0.5))


def _step_method(sim):
    """Choose RK4IP for one spatial mode, MPA otherwise."""

    if np.asarray(sim["midx"]).size == 1:
        sim["step_method"] = "RK4IP"
    else:
        sim["step_method"] = "MPA"
        extent = int(np.ceil(abs(_number(sim["MPA"]["M"])) / 2) * 2)
        sim["MPA"]["M"] = extent
        sim["MPA"]["coeff"] = MPA_AM_coeff(extent)[:, np.newaxis, :]
    return sim


def _operators(fiber, initial_condition, sim, fields):
    """Check the mode counts and build the operators both step methods share."""

    check_nummodes(sim, fiber, fields)

    Nt, num_modes = fields.shape
    overlap = np.asarray(fiber["SR"])
    overlap = overlap.reshape(overlap.shape + (1,) * (4 - overlap.ndim))
    fiber["SR"] = overlap
    num_spatial_modes = overlap.shape[0]
    fiber = betas_expansion_including_polarization_modes(sim, fiber, num_modes)

    dt = initial_condition["dt"]
    step = _number(dt)
    Omega = (
        2
        * np.pi
        * np.fft.ifftshift(
            np.linspace(-np.floor(Nt / 2), np.floor((Nt - 1) / 2), Nt)
        )
        / (Nt * step)
    ).reshape(-1, 1)
    D_op, sim = calc_D_op(fiber, sim, Nt, step, Omega, fields)
    sim["damped_freq_window"] = create_damped_freq_window(Nt)

    if "n2" not in fiber or np.asarray(fiber["n2"]).size == 0:
        fiber["n2"] = 2.3e-20
    n2_prefactor = _n2_prefactor(fiber, sim, Omega)
    n2_prefactor = n2_prefactor * sim["damped_freq_window"]
    scale = _number(sim["cs"]["cs"])
    if scale > 1 and _number(sim["cs"]["model"]) == 1:
        n2_prefactor = n2_prefactor / scale

    if "material" not in fiber:
        fiber["material"] = "silica"
    fiber, haw, hbw = Raman_model(fiber, sim, Nt, step)
    return (
        fiber, sim, step, Omega, D_op, n2_prefactor, haw, hbw, num_spatial_modes
    )


def GMMNLSE_propagate_with_adaptive(
    fiber, initial_condition, sim, gain_rate_eqn=None
):
    """Propagate one field with Cornell's adaptive step on the CPU."""

    fiber = _struct(fiber, "fiber")
    initial_condition = _struct(initial_condition, "initial_condition")
    sim = _struct(sim, "sim")
    fields = _pages(initial_condition["fields"])[:, :, -1]
    initial_condition["fields"] = fields

    sim = _step_method(sim)
    if _true(sim["gpu_yes"]):
        raise _PropagationError(
            "GMMNLSE_propagate_with_adaptive:GPUError",
            'No GPU is detected. Please set "sim.gpu_yes=false".',
        )

    if _number(sim["save_period"]) == 0:
        sim["save_period"] = fiber["L0"]
    save_period = _number(sim["save_period"])
    num_saves_total = _save_count(_number(fiber["L0"]), save_period)
    fiber, sim, step, Omega, D_op, n2_prefactor, haw, hbw, num_spatial_modes = (
        _operators(fiber, initial_condition, sim, fields)
    )
    Nt, num_modes = fields.shape
    G, saturation_parameter = gaussian_gain(fiber, sim, Omega)
    SK_info, SRa_info, SRb_info = calc_SRSK(fiber, sim, num_spatial_modes)

    save_points = num_saves_total + 1
    save_z = np.arange(save_points, dtype=float).reshape(-1, 1) * save_period
    At_noise = shot_noise(Nt, step, sim, num_modes)

    rate_gain = _number(sim["gain_model"]) == 2
    run_start = time.perf_counter()
    if rate_gain:
        from .rate_gain_propagation import SteppingCaller_adaptive_rategain

        A_out, Power, save_z, save_dz, T_delay, N = (
            SteppingCaller_adaptive_rategain(
                sim, gain_rate_eqn, save_z, save_points,
                {**initial_condition, "dt": step}, n2_prefactor, Omega, D_op,
                SK_info, SRa_info, SRb_info, haw, hbw, At_noise,
            )
        )
    else:
        A_out, save_z, save_dz, T_delay = SteppingCaller_adaptive(
            sim, G, saturation_parameter, save_z, save_points,
            {**initial_condition, "dt": step}, n2_prefactor, D_op, SK_info,
            SRa_info, SRb_info, haw, hbw, At_noise,
        )
    fulltime = time.perf_counter() - run_start

    foutput = {
        "z": save_z,
        "dz": save_dz,
        "fields": A_out,
        "dt": step,
        "betas": np.array(sim["betas"], copy=True),
        "seconds": fulltime,
        "t_delay": T_delay,
        "shot_noise": _drop_zero_imaginary(At_noise),
    }
    if rate_gain:
        foutput["Power"] = Power
        foutput["population"] = N
    return foutput


def _narrow_power(spectrum, scale):
    """Keep every ``scale``-th value of one ASE spectrum, scaled up."""

    spectrum = _pages(spectrum)[:, :, -1]
    kept = np.fft.fftshift(spectrum, axes=0)[:: int(scale)] * scale
    return np.fft.ifftshift(kept, axes=0)


def _recover_power(spectra, scale):
    """Interpolate ASE spectra back on the full grid, extrapolating the ends."""

    Nt = spectra.shape[0]
    scale = int(scale)
    index = np.linspace(1, Nt + 1, Nt * scale + 1)[:-1]
    if Nt % 2 == 1:
        moved = int(np.ceil((scale - 1) / 2))
        index = np.concatenate((index[index.size - moved:] - Nt,
                                index[:index.size - moved]))
    left = np.clip(np.floor(index).astype(int), 1, Nt - 1)
    weight = (index - left).reshape(-1, 1, 1)
    low, high = spectra[left - 1], spectra[left]
    return (low + (high - low) * weight) / scale


def _undo_scaling(foutput, scale, scaledFT_func, included=False):
    """Bring a narrowband result back on the full grid, ASE spectra included."""

    if scale > 1:
        foutput["dt"] = foutput["dt"] / scale
        scaled = foutput["fields"]
        if isinstance(scaled, Mapping):
            raise _PropagationError(
                "", "the narrowband recovery cannot read the two-direction fields "
                "of a linear oscillator",
            )
        foutput["fields"] = np.stack(
            [
                np.hstack(
                    [
                        scaledFT_func.recover(scaled[:, [midx], page], scale)
                        for midx in range(scaled.shape[1])
                    ]
                )
                for page in range(scaled.shape[2])
            ],
            axis=2,
        )
        if included:
            spectra = foutput["Power"]["ASE"]
            foutput["Power"]["ASE"] = {
                way: _recover_power(spectra[way], scale)
                for way in ("forward", "backward")
            }
    return foutput


def GMMNLSE_propagate(
    fiber, initial_condition, sim, gain_rate_eqn=None, *, rand=None
):
    """Select Cornell's propagation routine and undo the narrowband scaling."""

    initial_condition = _struct(initial_condition, "initial_condition")
    sim = _struct(sim, "sim")

    if _true(sim["rmc"]["model"]):
        matrices = sim["rmc"].get("matrices")
        if matrices is None or np.shape(np.atleast_2d(matrices))[0] == 1:
            sim["rmc"]["model"] = False

    gain_model = _number(sim["gain_model"])
    if gain_model not in (0, 1, 2):
        raise _PropagationError(
            "GMMNLSE_propagate:gain_modelError",
            '"sim.gain_model" can only be 0 (no gain), 1 (Gaussian gain), '
            "or 2 (rate-eqn gain).",
        )
    adaptive = True
    if gain_model == 2:
        if (
            _true(gain_rate_eqn["include_ASE"])
            or _true(gain_rate_eqn["reuse_data"])
            or _true(gain_rate_eqn["linear_oscillator"])
        ):
            adaptive = False
            if _true(sim["rmc"]["model"]):
                raise _PropagationError(
                    "GMMNLSE_propagate:rmc_modelError",
                    "Random mode coupling does not support computations with "
                    "ASE, reusing data, or of a linear oscillator.",
                )
    else:
        gain_rate_eqn = None
    coupled = _true(sim["rmc"]["model"])
    included = gain_model == 2 and _true(gain_rate_eqn["include_ASE"])

    scaledFT_func = narrowband_scaledFT()
    scale = _number(sim["cs"]["cs"])
    if scale > 1:
        fields = _pages(initial_condition["fields"])[:, :, -1]
        initial_condition["fields"] = np.hstack(
            [
                scaledFT_func.convert(fields[:, [midx]], scale)
                for midx in range(fields.shape[1])
            ]
        )
        initial_condition["dt"] = _number(initial_condition["dt"]) * scale
        if included:
            spectra = initial_condition["Power"]["ASE"]
            initial_condition["Power"] = {
                "ASE": {
                    way: _narrow_power(spectra[way], scale)
                    for way in ("forward", "backward")
                }
            }

    if not adaptive:
        # Imported here: rate_gain_propagation itself uses this module.
        from .rate_gain_propagation import GMMNLSE_propagate_without_adaptive

        foutput = GMMNLSE_propagate_without_adaptive(
            fiber, initial_condition, sim, gain_rate_eqn
        )
        return _undo_scaling(foutput, scale, scaledFT_func, included)

    if coupled:
        if rand is None:
            raise TypeError(
                "random mode coupling draws its input shot noise: give rand, a "
                "callable returning uniform numbers for a shape"
            )
        # Imported here: rmc_propagation itself uses this module.
        from .rmc_propagation import GMMNLSE_propagate_without_adaptive_rmc

        foutput = GMMNLSE_propagate_without_adaptive_rmc(
            fiber, initial_condition, sim, gain_rate_eqn, rand=rand
        )
    else:
        foutput = GMMNLSE_propagate_with_adaptive(
            fiber, initial_condition, sim, gain_rate_eqn
        )
    return _undo_scaling(foutput, scale, scaledFT_func)


__all__ = [
    "GMMNLSE_propagate",
    "GMMNLSE_propagate_with_adaptive",
    "SteppingCaller_adaptive",
]
