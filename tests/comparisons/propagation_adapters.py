"""Explicit adapters from one physical problem to six verified ports.

Contract: docs/comparisons/propagation-solvers.md.  Units, signs and options
only: no phase, gain, delay or sign is ever fitted here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np

from fibre_simulator.compat import gnlse, laserfun
from fibre_simulator.compat.cornell import algorithm_noise
from fibre_simulator.compat.cornell import propagation as cornell_propagation
try:
    from fibre_simulator.compat.gmmnlse import propagation as gmmnlse_propagation
except ModuleNotFoundError:  # the public version: GMMNLSE-Solver has no licence
    gmmnlse_propagation = None
from fibre_simulator.compat.pylaserpulse import base_components
from fibre_simulator.compat.pylaserpulse import grid as pylaserpulse_grid
from fibre_simulator.compat.pylaserpulse import pulse as pylaserpulse_pulse

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from fibre_simulator.compat import pyofss

from tests.comparisons.propagation_references import compensated, raman_time

LIGHT_M_PER_PS = 2.99792458e-4
N2 = 2.3e-20


def _timed(call):
    with contextlib.redirect_stdout(io.StringIO()):
        started = time.perf_counter()
        value = call()
        seconds = time.perf_counter() - started
    return value, seconds


def _betas(problem):
    return [problem.beta2, problem.beta3]


def _betas_column(problem):
    """beta0 to beta3; both MATLAB-born solvers take loss as an imaginary beta0."""

    beta0 = 0.05j * np.log(10) * problem.loss_db_per_m if problem.loss_db_per_m else 0.0
    return np.array([[beta0], [0.0], [problem.beta2], [problem.beta3]])


# ------------------------------- laserfun -------------------------------
def run_laserfun(problem, tolerance):
    """LSODA; a Blow-Wood shaped (fR, tau1, tau2) is the only Raman choice."""

    options = {}
    if problem.raman is not None:
        kind, *values = problem.raman
        if kind != "blow-wood":
            raise NotImplementedError("laserfun accepts (fR, tau1, tau2) only")
        options = {"raman": True, "custom_raman": tuple(values)}
    pulse = laserfun.Pulse(
        npts=problem.points,
        time_window_ps=problem.window,
        center_wavelength_nm=problem.wavelength_nm,
    )
    pulse.at = problem.field
    fibre = laserfun.Fiber(
        length=problem.length,
        center_wl_nm=problem.wavelength_nm,
        dispersion_format="GVD",
        dispersion=_betas(problem),
        gamma_W_m=problem.gamma,
        loss_dB_per_m=problem.loss_db_per_m,
    )
    result, seconds = _timed(
        lambda: laserfun.NLSE(
            pulse, fibre, nsaves=2, rtol=tolerance, atol=tolerance,
            shock=problem.shock, print_status=False, max_steps=10**7,
            **options,
        )
    )
    return result.AT[-1], seconds


# ----------------------------- gnlse-python -----------------------------
def run_gnlse(problem, tolerance, raman_model=None, absolute=None, inclusive=True):
    """RK45; the inclusive native grid receives a (N-1) dt window, the corrected one N dt."""

    setup = gnlse.GNLSESetup()
    setup.resolution = problem.points
    setup.time_window = (problem.points - inclusive) * problem.dt
    setup.wavelength = problem.wavelength_nm
    setup.fiber_length = problem.length
    setup.z_saves = 2
    setup.nonlinearity = problem.gamma
    setup.pulse_model = problem.field
    setup.self_steepening = problem.shock
    setup.rtol = tolerance
    setup.atol = tolerance if absolute is None else absolute
    if problem.beta2 or problem.beta3 or problem.loss_db_per_m:
        setup.dispersion_model = gnlse.DispersionFiberFromTaylor(
            problem.loss_db_per_m, _betas(problem)
        )
    if raman_model is not None:
        setup.raman_model = raman_model
    elif problem.raman is not None:
        kind, fraction, tau1, tau2 = problem.raman
        model = {
            "blow-wood": gnlse.raman_blowwood,
            "lin-agrawal": gnlse.raman_linagrawal,
        }[kind]
        expected = {"blow-wood": 0.18, "lin-agrawal": 0.245}[kind]
        if (fraction, tau1, tau2) != (expected, 12.2e-3, 32e-3):
            raise NotImplementedError("gnlse-python models have fixed constants")
        setup.raman_model = model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        model = gnlse.GNLSE(setup)
        result, seconds = _timed(model.run)
    return result.At[-1], seconds


# -------------------------------- pyofss --------------------------------
def run_pyofss(problem, steps, *, kappa=None, method="RK4IP"):
    """RK4IP; ``kappa`` compensates the native Raman factor publicly."""

    gamma, options = problem.gamma, {}
    if problem.raman is not None:
        kind, fraction, tau1, tau2 = problem.raman
        if kind != "blow-wood":
            raise NotImplementedError("pyofss has one Raman shape")
        if kappa is not None:
            gamma, fraction = compensated(gamma, fraction, kappa)
        options = {"use_all": True, "tau_1": tau1, "tau_2": tau2, "f_R": fraction}

    if problem.loss_db_per_m:
        options["alpha"] = pyofss.convert_alpha_to_linear(problem.loss_db_per_m)

    def call():
        domain = pyofss.Domain(
            total_bits=1,
            samples_per_bit=problem.points,
            bit_width=problem.window,
            centre_nu=problem.omega0 / (2 * np.pi),
        )
        fibre = pyofss.Fibre(
            length=problem.length,
            beta=[0.0, 0.0, *_betas(problem)],
            gamma=gamma,
            method=method,
            total_steps=steps,
            self_steepening=problem.shock,
            **options,
        )
        return fibre(domain, problem.field)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return _timed(call)


# ----------------------------- pyLaserPulse -----------------------------
def _raman_file(path, raman, scaling):
    """Write the native tabulated format: fs, parallel, perpendicular."""

    kind, _, tau1, tau2 = raman if raman else ("blow-wood", 0.0, 12.2e-3, 32e-3)
    # 2002 fs is no multiple of the grids used: int(maximum / dt) is stable.
    delay = np.arange(0, 2003.0)  # fs
    curve = raman_time(kind, delay * 1e-3, tau1, tau2)
    lines = ["parallel to orthogonal scaling", repr(float(scaling)), "",
             "Delay (fs)\tParallel component\tPerpendicular component"]
    lines += [
        "\t".join(repr(float(v)) for v in row)
        for row in np.column_stack((delay, curve, curve))
    ]
    path.write_text("\n".join(lines) + "\n")


RAMAN_TABLE_PS = 2.002


def pylaserpulse_fibre(
    problem, tolerance, directory, *, kappa=None, scaling=1e30, raman_path=None
):
    """Build the native step-index fibre with imposed Taylor dispersion.

    gamma is imposed through n2 only.  ``scaling`` = 1e30 removes the
    orthogonal Raman column, absent from a single-polarisation equation.
    """

    light = 299792458.0
    dt = problem.dt * 1e-12
    centre = light / (problem.wavelength_nm * 1e-9)
    half = 1 / (2 * dt)
    limits = [1.1 * light / (centre + half), light / (centre - half)]
    grid = pylaserpulse_grid.grid(
        problem.wavelength_nm * 1e-9, limits,
        problem.points * dt * (1 - 1e-9), verbose=False,
    )
    if grid.points != problem.points or abs(grid.dt / dt - 1) > 1e-12:
        raise RuntimeError("pyLaserPulse grid differs from the shared grid")
    directory = Path(directory)
    loss = directory / "loss.csv"
    per_km = 1000 * problem.loss_db_per_m
    loss.write_text(f"0.1,{per_km}\n1.0,{per_km}\n9.0,{per_km}\n")
    sellmeier = directory / "sellmeier.dat"
    # Constant index: dispersion is imposed below, and a real silica fit turns
    # NaN beyond its 9.9 um pole, which the native step control never leaves.
    sellmeier.write_text("B C\n1.0 0.0\n0.1 0.0\n")
    if raman_path is None:
        raman_path = directory / "raman.dat"
        _raman_file(raman_path, problem.raman, scaling)
    gamma = problem.gamma
    fraction = problem.raman[1] if problem.raman else 0.0
    if problem.raman and kappa is not None:
        gamma, fraction = compensated(gamma, fraction, kappa)

    def build(n2):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return base_components.step_index_passive_fibre(
                grid, problem.length, str(loss), str(raman_path), 8.2e-6, 0.12,
                1e30, n2, fraction, tolerance, str(sellmeier),
            )

    unit = build(1e-20).gamma  # 1/(W m) for n2 = 1e-20 m2/W
    fibre = build(1e-20 * gamma / unit)
    fibre.override_dispersion_using_Taylor_coefficients(
        [problem.beta2 * 1e-24, problem.beta3 * 1e-36]
    )
    return grid, fibre


def run_pylaserpulse(
    problem, tolerance, *, conjugate=True, sections=1, **options
):
    """Native exp(+iWt) synthesis: conjugate in, conjugate out.

    ``sections`` cuts the fibre into equal pieces run one after the other.  The
    native step grows without limit as long as the photon number holds, which
    weak waves beside a constant one never disturb: only a cut bounds it.
    """

    if not problem.shock and problem.gamma:
        raise NotImplementedError("pyLaserPulse cannot switch the shock off")
    flip = np.conj if conjugate else np.array
    with tempfile.TemporaryDirectory() as directory:
        grid, fibre = pylaserpulse_fibre(
            dataclasses.replace(problem, length=problem.length / sections),
            tolerance, directory, **options
        )
        state = np.random.get_state()
        try:
            pulse = pylaserpulse_pulse.pulse(
                0.1e-12, 1.0, "sech", 1e6, grid, quantum_noise_seed=1
            )
        finally:
            np.random.set_state(state)
        pulse.field = np.stack((flip(problem.field), 0j * problem.field))
        seconds = 0.0
        for _ in range(sections):
            result, spent = _timed(lambda: fibre.propagate(pulse))
            pulse, seconds = result, seconds + spent
    if np.any(result.field[1]):
        raise RuntimeError("the empty polarisation received light")
    return flip(result.field[0]), seconds


# --------------------------- legacy GMMNLSE ---------------------------
def gmmnlse_inputs(problem, steps, *, parallel=0, tolerance=1e-13):
    """Native (fiber, initial_condition, sim) for the legacy solver.

    The source cannot index an all-zero overlap tensor: a linear problem is
    given gamma = 1e-30 1/(W m) instead of zero.
    """

    fraction = 0.0
    gamma = problem.gamma or 1e-30
    if problem.raman is not None:
        if problem.raman[0] != "blow-wood" or problem.raman[2:] != (12.2e-3, 32e-3):
            raise NotImplementedError("legacy GMMNLSE fixes tau1 and tau2")
        fraction = problem.raman[1]
    fibre = {
        "betas": _betas_column(problem),
        "SR": np.full(
            (1, 1, 1, 1),
            gamma * LIGHT_M_PER_PS / (N2 * problem.omega0),
        ),
        "L0": problem.length,
    }
    simulation = {
        "f0": problem.omega0 / (2 * np.pi), "fr": fraction,
        "sw": 1.0 if problem.shock else 0.0,
        "deltaZ": problem.length / steps, "save_period": 0.0,
        "M": max(parallel, 1), "n_tot_max": 200, "n_tot_min": 1,
        "tol": tolerance, "single_yes": 0, "gpu_yes": 0,
        "mpa_yes": 1 if parallel else 0, "SK_factor": 1.0,
        "check_nan": 1, "verbose": 0,
    }
    initial = {"fields": problem.field.reshape(-1, 1), "dt": problem.dt}
    return fibre, initial, simulation


def run_gmmnlse(problem, steps, **options):
    """Strang splitting with RK4, or MPA when ``parallel`` planes are asked."""

    inputs = gmmnlse_inputs(problem, steps, **options)
    result, seconds = _timed(
        lambda: gmmnlse_propagation.GMMNLSE_propagate(*inputs)
    )
    return result["fields"][:, 0, -1], seconds


# -------------------------------- Cornell --------------------------------
def cornell_inputs(problem, threshold, *, quiet=1.0):
    """Native (fiber, initial_condition, sim) for Cornell's solver.

    ``quiet`` scales power up and SR down: same physics, less shot noise.
    """

    if not problem.shock and problem.gamma:
        raise NotImplementedError("Cornell cannot switch the shock off")
    if problem.raman is not None and problem.raman != (
        "lin-agrawal", 0.245, 12.2e-3, 32e-3
    ):
        raise NotImplementedError("Cornell fixes the silica response")
    fibre = {
        "betas": _betas_column(problem),
        "SR": np.array(
            [[problem.gamma * LIGHT_M_PER_PS / (N2 * problem.omega0) / quiet]]
        ),
        "n2": N2, "L0": problem.length, "material": "silica",
    }
    simulation = {
        "midx": np.array([[1.0]]), "f0": problem.omega0 / (2 * np.pi),
        "save_period": 0.0, "scalar": 1.0, "ellipticity": 0.0, "gpu_yes": 0.0,
        "include_Raman": 0.0 if problem.raman is None else 1.0,
        "gain_model": 0.0, "pulse_centering": 0.0, "progress_bar": 0.0,
        "adaptive_dz": {"threshold": threshold},
        "cs": {"cs": 1.0, "model": 1.0}, "rmc": {"model": 0.0},
    }
    initial = {
        "fields": np.sqrt(quiet) * problem.field.reshape(-1, 1),
        "dt": problem.dt,
    }
    return fibre, initial, simulation


def run_cornell(problem, threshold, *, quiet=1.0, seed=20261225):
    """Embedded RK4(3) in the interaction picture, shot noise included."""

    inputs = cornell_inputs(problem, threshold, quiet=quiet)
    algorithm_noise._seed_octave_rng(seed)
    result, seconds = _timed(
        lambda: cornell_propagation.GMMNLSE_propagate(*inputs)
    )
    return result["fields"][:, 0, -1] / np.sqrt(quiet), seconds


__all__ = [
    "cornell_inputs", "gmmnlse_inputs", "run_cornell", "run_gmmnlse", "run_gnlse", "run_laserfun",
    "run_pylaserpulse", "run_pyofss",
]
