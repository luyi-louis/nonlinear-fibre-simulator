"""The course problems given to the six ported solvers, and their exact answers.

Units here: ps, m, W, 1/ps.  Fields follow the course carrier exp(+i w0 t); the
adapters of tests/comparisons expect exp(-i w0 t), hence one conjugation on
the way in and one on the way out.  Nothing is fitted: no phase, gain or delay.
"""

from dataclasses import dataclass
import functools

import numpy as np

from tests.comparisons import propagation_adapters as adapters
from tests.comparisons.propagation_references import Problem, self_steepened_gaussian
from tests.theory import course_solutions as cs

# Standard fibre of [C] p. 32 and the 10 ps pulse of its figures.
BETA2, GAMMA, LOSS_DB_KM = -0.0217, 1.2e-3, 0.2
T0 = 10 / (2 * np.sqrt(np.log(2)))
L_D = cs.dispersion_length(T0, BETA2)
OMEGA0 = 2 * np.pi * 299792.458 / 1550  # rad/ps
SILICA = (12.2e-3, 32e-3)  # tau1, tau2 of the Raman response, ps
ONE_OSCILLATOR = ("blow-wood", 0.18, *SILICA)
TWO_PARTS = ("lin-agrawal", 0.245, *SILICA)  # 21 % of a slower part, 96 fs


def silica_response(offset, kind):
    fast = cs.raman_response(offset, *SILICA)
    return fast if kind == "blow-wood" else 0.79 * fast + 0.21 * cs.boson_response(offset, 96e-3)


def as_sampled_by(solver, dt, points):
    """The silica response summed on the time grid the way each code does it; read in its source, not fitted."""
    how = {"gnlse-python": dict(early=0.5)}.get(solver, {})
    if solver.startswith("pyLaserPulse"):  # a 2002 fs table, resampled end to end and scaled to unit sum
        count = int(2.002 / dt)
        how = dict(unit_area=True, stretch=2.002 / (count - 1) / dt)
        points = min(points, count)

    def response(offset, kind):
        slow = None if kind == "blow-wood" else (0.21, 96e-3)
        return cs.sampled_silica(offset, *SILICA, dt, points, slow=slow, **how)

    return response


ROOT_2PI = np.sqrt(2 * np.pi)
WEAK_WAVES = 1e-13  # tolerance wherever weak waves are compared


def pylaserpulse(problem, tolerance, **options):
    """In 1000 sections beside a constant wave: its step has no upper limit there (see test_solvers_kerr)."""
    return adapters.run_pylaserpulse(problem, tolerance, sections=1000 if tolerance <= WEAK_WAVES else 1, **options)


SOLVERS = {  # problem, tolerance
    "laserfun": lambda p, tol: adapters.run_laserfun(p, tol),
    "gnlse-python": lambda p, tol: adapters.run_gnlse(p, tol),
    "pyofss": lambda p, tol: adapters.run_pyofss(p, 1500),
    "GMMNLSE": lambda p, tol: adapters.run_gmmnlse(p, 1500),
    "pyLaserPulse": pylaserpulse,
    "Cornell": lambda p, tol: adapters.run_cornell(p, tol, quiet=1e12),
    # Same codes with their known Raman factor undone from outside.
    "pyofss, Raman factor undone": lambda p, tol: adapters.run_pyofss(p, 1500, kappa=1 / p.window),
    "pyLaserPulse, Raman factor undone": lambda p, tol: pylaserpulse(p, tol, kappa=ROOT_2PI),
}
COARSEST_PYLASERPULSE = 0.0258  # ps; its grid refuses a longer time step at 1550 nm
if adapters.gmmnlse_propagation is None:
    del SOLVERS["GMMNLSE"]


def here(*names):
    """These codes, less the one that the public version does not have."""
    return tuple(name for name in names if name in SOLVERS)


WITHOUT_SHOCK = here("laserfun", "gnlse-python", "pyofss", "GMMNLSE")
SHOCK_ONLY = here("pyLaserPulse", "Cornell")  # they always apply self-steepening
SIX = WITHOUT_SHOCK + SHOCK_ONLY
UNDONE = here("pyofss, Raman factor undone", "pyLaserPulse, Raman factor undone")


@dataclass(frozen=True)
class Case:
    """One course problem: what to run, and the exact field in the course convention."""

    problem: Problem
    exact: np.ndarray
    solvers: tuple


def axis(points, dt, finer=1):
    points, dt = points * finer, dt / finer
    return (np.arange(points) - points // 2) * dt


def problem(name, t, field, length, **physics):
    return Problem(name, t[1] - t[0], np.conj(field) + 0j, length, **physics)


@functools.lru_cache(maxsize=None)
def solve(solver, case_name, finer=1):
    """(output, exact) fields of one solver, in the course convention.

    ``finer`` divides the time step.  pyLaserPulse receives the same window with
    the time step its own grid accepts.
    """
    case = CASES[case_name](finer)
    if solver.startswith("pyLaserPulse") and case.problem.dt > COARSEST_PYLASERPULSE:
        case = CASES[case_name](2 ** int(np.ceil(np.log2(case.problem.dt / COARSEST_PYLASERPULSE))))
    tolerance = WEAK_WAVES if case_name in WEAK_LINES else 1e-10
    return np.conj(SOLVERS[solver](case.problem, tolerance)[0]), case.exact


def deviation(field, exact):
    """Largest difference between complex fields, relative to the exact peak."""
    return float(np.max(np.abs(field - exact)) / np.max(np.abs(exact)))


# ------------------------------------------------------------------ one effect at a time
def loss(finer=1):
    t = axis(256, 0.4, finer)
    start = cs.gaussian(t, T0, 1e-3)
    exact = start * np.exp(-cs.loss_per_metre(LOSS_DB_KM) * 100e3 / 2)
    return Case(problem("loss", t, start, 100e3, loss_db_per_m=LOSS_DB_KM / 1000), exact, SIX)


def dispersion(finer=1, lengths=4, chirp=0):
    t, z = axis(1024, 0.4, finer), lengths * L_D
    start = cs.gaussian(t, T0, 1e-3, chirp)
    return Case(problem("dispersion", t, start, z, beta2=BETA2), cs.gaussian_dispersed(t, T0, 1e-3, BETA2, z, chirp), SIX)


def two_pulses(finer=1, lengths=2):
    """Two unequal pulses 25 ps apart ([C] annex B); dispersion is linear, so they add up."""
    t, z = axis(1024, 0.4, finer), lengths * L_D
    pair = lambda s: cs.gaussian_dispersed(t + 10, T0, 1e-3, BETA2, s) + cs.gaussian_dispersed(t - 15, 0.6 * T0, 4e-4, BETA2, s)
    return Case(problem("pair", t, pair(0), z, beta2=BETA2), pair(z), SIX)


def third_order(finer=1):
    """beta3 alone over five lengths t0^3/beta3, as in [P] p. 90."""
    t, beta3 = axis(2048, 0.1, finer), 1e-4
    start = cs.gaussian(t, 1.0, 1e-3)
    return Case(problem("third", t, start, 5 / beta3, beta3=beta3), cs.gaussian_third_order(t, 1.0, 1e-3, beta3, 5 / beta3), SIX)


def modulation(finer=1, shock=False, phi_max=3.5 * np.pi):
    """Last spectrum of [C] fig. 3.5, reached with 1 W over 9.16 km."""
    t, z = axis(1024, 0.1, finer), phi_max / GAMMA
    start = cs.gaussian(t, T0, 1.0)
    if shock:
        exact = np.conj(self_steepened_gaussian(t, T0, 1.0, GAMMA, OMEGA0, z))
        return Case(problem("spm-shock", t, start, z, gamma=GAMMA, shock=True), exact, SIX)
    return Case(problem("spm", t, start, z, gamma=GAMMA), cs.self_phase_modulation(start, GAMMA, z), WITHOUT_SHOCK)


def modulation_with_loss(finer=1):
    """50 km at 0.2 dB/km: only 19.5 km of them count."""
    t, alpha = axis(1024, 0.1, finer), cs.loss_per_metre(LOSS_DB_KM)
    start = cs.gaussian(t, T0, 0.1)
    return Case(
        problem("spm-loss", t, start, 50e3, gamma=GAMMA, loss_db_per_m=LOSS_DB_KM / 1000),
        cs.self_phase_modulation(start, GAMMA, 50e3, alpha), WITHOUT_SHOCK,
    )


def soliton(finer=1, order=1, quarter_turns=2):
    """[C] fig. 3.10 and 3.11; quarter_turns counts quarters of the period pi/2 L_D."""
    t, z = axis(1024, 0.2, finer), quarter_turns * np.pi / 8 * L_D
    start = order * cs.soliton(t, T0, BETA2, GAMMA, 0)
    return Case(problem(f"soliton{order}", t, start, z, beta2=BETA2, gamma=GAMMA), cs.soliton(t, T0, BETA2, GAMMA, z, order), WITHOUT_SHOCK)


# ------------------------------------------------------------------------- Raman alone
def delayed(power, dt, response):
    """Silica response convolved with the power, from its transform."""
    offsets = 2 * np.pi * np.fft.fftfreq(power.size, dt)
    return np.fft.ifft(np.fft.fft(power) * response(offsets, "blow-wood")).real


def raman_pulse(finer=1, response=silica_response):
    """A 100 fs pulse without dispersion: the power is frozen, Raman only delays the phase."""
    t = axis(1024, 0.004, finer)
    start = cs.gaussian(t, 0.1, 1000.0)
    z = 5 / (GAMMA * 1000)
    exact = cs.raman_only(start, delayed(abs(start) ** 2, t[1] - t[0], response), GAMMA, z, 0.18)
    return Case(problem("raman", t, start, z, gamma=GAMMA, raman=ONE_OSCILLATOR), exact, WITHOUT_SHOCK + ("pyofss, Raman factor undone",))


# --------------------------------------------- one strong wave and weak neighbours
SEED = 1e-5  # amplitude of each neighbour relative to the pump


def seeded(name, points, window, pump, length, bins, both, solvers, *, beta2, gamma, shock=False, raman=None, seed=SEED, response=silica_response):
    """Constant pump plus weak waves on exact grid lines; returns the case and its lines."""
    t, bins = axis(points, window / points), np.asarray(bins)
    lines = np.concatenate((bins, -bins)) if both else bins
    phases = np.exp(2j * np.pi * np.random.default_rng(1).random(lines.size))
    seeds = dict(zip(lines.tolist(), seed * np.sqrt(pump) * phases))
    wave = lambda k: np.exp(2j * np.pi * k * t / window)
    start = np.sqrt(pump) + sum(a * wave(k) for k, a in seeds.items())
    lost_area = raman[1] * (response(0.0, raman[0]) - 1).real if raman else 0
    turn = np.exp(-1j * gamma * pump * (1 + lost_area) * length)
    exact = np.sqrt(pump) * turn + 0 * t
    for k in bins.tolist():
        offset = 2 * np.pi * k / window
        delayed_part = raman[1] * (response(offset, raman[0]) - 1) if raman else 0
        matrix = cs.weak_sidebands(offset, length, pump, gamma, beta2, raman=delayed_part, carrier=OMEGA0 if shock else np.inf, pump=lost_area)
        up, down = matrix @ np.array([seeds[k], np.conj(seeds.get(-k, 0))])
        exact = exact + turn * (up * wave(k) + np.conj(down) * wave(-k))
    return Case(problem(name, t, start, length, beta2=beta2, gamma=gamma, shock=shock, raman=raman), exact, solvers)


def line(field, k):
    """Complex amplitude of one line, k steps above the pump in frequency."""
    points = field.size
    return np.sum(field * np.exp(-2j * np.pi * k * (np.arange(points) - points // 2) / points)) / points


def line_deviation(field, exact, bins):
    """Largest error on the weak lines, relative to the strongest of them and not to the pump."""
    found, wanted = (np.array([line(f, k) for k in bins]) for f in (field, exact))
    return float(np.max(np.abs(found - wanted)) / np.max(np.abs(wanted)))


RAMAN_BINS = tuple(range(9, 190, 9))  # 1.1 to 23.1 THz
MIXING_BINS = tuple(range(2, 51, 2))  # 20 to 500 GHz


def raman_gain(finer=1, shock=False, silica=ONE_OSCILLATOR, response=silica_response):
    """100 W over 40 m of a normally dispersive fibre: the gain curve of [C] fig. 4.2 in one run."""
    return seeded(
        "gain-shock" if shock else "gain", 2048 * finer, 8.192, 100.0, 40.0, RAMAN_BINS, True,
        ("Cornell",) if silica is TWO_PARTS
        else here("laserfun", "GMMNLSE", "pyLaserPulse") + UNDONE if shock
        else WITHOUT_SHOCK + ("pyofss, Raman factor undone",),
        beta2=2e-3, gamma=GAMMA, shock=shock, raman=silica, response=response,
    )


def four_wave_mixing(finer=1, shock=False, seed=SEED):
    """[C] fig. 3.22: 0 dBm of pump, 10 km, idler against wavelength offset.

    The 25 weak waves also mix with one another: 2e-4 with this seed, ten times
    less with a seed ten times smaller.
    """
    return seeded("fwm-shock" if shock else "fwm", 256 * finer, 100.0, 1e-3, 10e3, MIXING_BINS, False,
                  SIX if shock else WITHOUT_SHOCK, beta2=-0.179e-3, gamma=3.3e-3, shock=shock, seed=seed)


def cross_phase(finer=1):
    """A weak wave 500 GHz away turns twice as fast as the 1 W pump, over 1 km."""
    return seeded("xpm", 256 * finer, 100.0, 1.0, 1e3, (50,), False, WITHOUT_SHOCK, beta2=BETA2, gamma=GAMMA)


CASES = {
    name: functools.lru_cache(maxsize=None)(build)
    for name, build in {
        "loss": loss,
        "dispersion 2 L_D": lambda f=1: dispersion(f, 2),
        "dispersion 4 L_D": dispersion,
        "chirp +2": lambda f=1: dispersion(f, 0.4, 2),
        "two pulses": two_pulses,
        "third order": third_order,
        "self-phase modulation": modulation,
        "self-phase modulation, shock": lambda f=1: modulation(f, True),
        "self-phase modulation, loss": modulation_with_loss,
        "soliton 1": soliton,
        "soliton 2": lambda f=1: soliton(f, 2),
        "Raman pulse": raman_pulse,
        "Raman gain": raman_gain,
        "Raman gain, shock": lambda f=1: raman_gain(f, True),
        "Raman gain, two-part silica": lambda f=1: raman_gain(f, True, TWO_PARTS),
        "four-wave mixing": four_wave_mixing,
        "four-wave mixing, shock": lambda f=1: four_wave_mixing(f, True),
        "cross-phase modulation": cross_phase,
    }.items()
}
WEAK_LINES = {
    "Raman gain": RAMAN_BINS + tuple(-k for k in RAMAN_BINS),
    "Raman gain, shock": RAMAN_BINS + tuple(-k for k in RAMAN_BINS),
    "Raman gain, two-part silica": RAMAN_BINS + tuple(-k for k in RAMAN_BINS),
    "four-wave mixing": tuple(-k for k in MIXING_BINS),
    "four-wave mixing, shock": tuple(-k for k in MIXING_BINS),
    "cross-phase modulation": (50,),
}


def verdict(solver, case_name, finer=1):
    """Deviation of one solver on one case, on the weak lines where there are some."""
    field, exact = solve(solver, case_name, finer)
    if case_name in WEAK_LINES:
        return line_deviation(field, exact, WEAK_LINES[case_name])
    return deviation(field, exact)


def verdict_as_sampled(solver, case_name, finer=1):
    """Same, against the exact solution for the response as this code samples it: only true errors remain."""
    field, _ = solve(solver, case_name, finer)
    dt = CASES[case_name](finer).problem.dt
    response = as_sampled_by(solver, dt, field.size)
    if case_name == "Raman pulse":
        return deviation(field, raman_pulse(finer, response).exact)
    silica = TWO_PARTS if "two-part" in case_name else ONE_OSCILLATOR
    exact = raman_gain(finer, case_name != "Raman gain", silica, response).exact
    return line_deviation(field, exact, WEAK_LINES[case_name])
