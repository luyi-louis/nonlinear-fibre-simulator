"""Rare-earth amplifiers: the ports fed with the fibre of the course, and the files for the owner.

    PYTHONPATH=src python3 -B -W ignore -m tests.theory.run_erbium [folder for erbium.mat and erbium.json]

Ports     Cornell MMTools (steady-state rate equations, Gaussian gain) and pyLaserPulse (doped fibre).
          The old GMMNLSE solver has no gain.
Imposed   the values of [C] table 2.1: sections, density, lifetime, 50 um^2, overlap 1.
Adapters  powers are averages: a continuous wave fills the window, repeated without a gap (Cornell)
          or every second window (pyLaserPulse refuses a full duty, so the field carries twice the power).
"""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from fibre_simulator.compat.cornell import algorithm_noise, propagation, rate_gain_propagation
from fibre_simulator.compat.pylaserpulse import base_components, grid, pulse
from tests.theory import erbium_solutions as es

C = es.COURSE
ALPHA = es.absorption(C["density"], C["pump_section"])  # 2 /m
GAIN = es.absorption(C["density"], C["signal_section"])  # 1.2 /m
PUMP_SAT = es.pump_saturation(C["pump_wavelength"], C["area"], C["lifetime"], C["pump_section"])  # 1.01 mW
SCALE = np.array([es.ion_scale(C[w], C["density"], C["area"], C["lifetime"]) for w in ("pump_wavelength", "signal_wavelength")])
CORE, APERTURE = 2.9e-6, 0.2963  # a real erbium fibre of the pyLaserPulse catalogue
NONE = np.zeros((0, 0))


def exact(pump, signal, length):
    """Pump and signal at the end of the fibre of the course: [C] 2.34 and 2.35."""
    return es.two_level_output([pump, signal], SCALE, [ALPHA, GAIN], [0, GAIN], length)[0]


# ------------------------------------------------------------------------ Cornell
def _axis(values):
    return np.asarray(values, dtype=float).reshape(1, 1, 1, 1, 1, 1, 1, -1)


def cornell_settings(length, saves, longest, points=16, dt=1.0, wavelength=C["signal_wavelength"]):
    fibre = {"betas": np.zeros((2, 1)), "SR": np.array([[2e10]]), "n2": 0.0, "L0": length, "material": "silica"}
    sim = {
        "midx": np.array([[1.0]]), "f0": es.LIGHT / wavelength * 1e-12, "save_period": length / saves, "dz": longest, "scalar": 1.0,
        "ellipticity": 0.0, "gpu_yes": 0.0, "include_Raman": 0.0, "gain_model": 2.0, "pulse_centering": 0.0, "progress_bar": 0.0,
        "adaptive_dz": {"threshold": 1e-6, "max_dz": longest}, "cs": {"cs": 1.0, "model": 1.0}, "rmc": {"model": 0.0},
        "MPA": {"M": 10.0, "n_tot_max": 20.0, "n_tot_min": 2.0, "tol": 1e-6},
    }
    return fibre, sim


def cornell_ions(pump, points, dt, *, counter=0.0, ase=False, pump_sections=None, signal_sections=None, lifetime=C["lifetime"]):
    """Cornell's two-level structure holding the values of the course; lengths in um as in the source."""
    um2, area = 1e12, C["area"] * 1e12
    return {
        "gain_medium": "Yb", "energy_levels": ["ground", "excited"], "core_diameter": 2 * np.sqrt(area / np.pi),
        "N_total": C["density"] * 1e-18, "overlap_factor": {"pump": 1 / area, "signal": 1 / area}, "pump_wavelength": C["pump_wavelength"] * 1e9,
        "cross_sections_pump": _axis(pump_sections or (C["pump_section"], 0.0)) * um2,
        "cross_sections": np.repeat(_axis(signal_sections or (C["signal_section"],) * 2) * um2, points, axis=4),
        "N": {"eqn": {"tau": lifetime}}, "GammaN": NONE, "FmFnN": NONE, "plusminus": _axis([-1, 1]), "N_idx": np.array([[1.0, 2.0]]),
        "t_rep": points * dt * 1e-12, "copump_power": pump, "counterpump_power": counter, "ignore_ASE": float(not ase), "include_ASE": ase,
        "sponASE_spatial_modes": 1.0, "linear_oscillator": 0.0, "reuse_data": 0.0, "saved_data": NONE, "verbose": 0.0, "tol": 1e-7, "max_iterations": 30.0,
    }


def cornell(pump, signal, length, steps, saves=1, *, adaptive=False, points=16, dt=1.0, counter=0.0, ase=False, seed=None, **ions):
    """Positions, pump and signal powers at each save point, and the native output."""
    fibre, sim = cornell_settings(length, saves, length / steps, points, dt)
    gain = cornell_ions(pump, points, dt, counter=counter, ase=ase, **ions)
    start = {"fields": np.full((points, 1), np.sqrt(signal), dtype=complex), "dt": dt}
    if ase:
        start["Power"] = {"ASE": {"forward": np.zeros((points, 1)), "backward": np.zeros((points, 1))}}
    if seed is not None:
        algorithm_noise._seed_octave_rng(seed)
    if adaptive:
        out = propagation.GMMNLSE_propagate(fibre, start, sim, gain)
    else:
        out = rate_gain_propagation.GMMNLSE_propagate_without_adaptive(fibre, start, sim, gain)
    return np.ravel(out["z"]), np.ravel(out["Power"]["pump"]["forward"]), np.mean(abs(out["fields"][:, 0, :]) ** 2, axis=0), out


def cornell_saturated(field, dt, length, gain, fwhm, saturation, longest):
    """Gain of given shape and saturation energy (J): Cornell's gain model 1."""
    fibre, sim = cornell_settings(length, 1, longest)
    sim["gain_model"] = 1.0
    fibre.update(gain_coeff=gain, gain_fwhm=fwhm, saturation_energy=saturation * 1e9)
    out = propagation.GMMNLSE_propagate(fibre, {"fields": field.reshape(-1, 1), "dt": dt}, sim)
    return out["fields"][:, 0, -1]


# ------------------------------------------------------------------- pyLaserPulse
def _tables(folder, pump, signal):
    """The files the port reads: no loss, constant index, short Raman table, flat sections (nm, emission, absorption)."""
    folder = Path(folder)
    (folder / "loss.csv").write_text("0.1,0.0\n1.0,0.0\n9.0,0.0\n")
    (folder / "sellmeier.dat").write_text("B C\n1.0 0.0\n0.1 0.0\n")
    (folder / "raman.dat").write_text("scaling\n1e30\n\nfs\n" + "".join(f"{t}\t{np.exp(-t / 32)}\t{np.exp(-t / 32)}\n" for t in range(503)))
    rows = [(w, pump[1], pump[0]) for w in range(900, 1101, 5)] + [(w, signal[1], signal[0]) for w in range(1400, 1701, 5)]
    (folder / "sections.dat").write_text("".join(f"{w}.0\t{e!r}\t{a!r}\n" for w, e, a in rows))
    return folder


TINY = 1e-40  # m^2, stands for zero: the port takes the logarithm of the table


def doped_fibre(length, pump, *, geometry="course", both_ways=True, window=1e-12, density=C["density"]):
    """The port's fibre on a grid around 1550 nm, pumped at 980 nm; ``both_ways`` picks the fixed-step solver.

    geometry "course": area 50 um^2 and overlap 1 imposed; "own": what the port computes for a 2.9 um core.
    """
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        folder = _tables(folder, (C["pump_section"], TINY), (C["signal_section"],) * 2)
        axis = grid.grid(C["signal_wavelength"], [1400e-9, 1700e-9], window)
        rate = 0.5 / axis.t_range
        bounds = {"co_pump_power": pump, "co_pump_wavelength": C["pump_wavelength"], "co_pump_bandwidth": 1e-10}
        if both_ways:
            bounds["counter_pump_power"] = 0
        fibre = base_components.step_index_active_fibre(
            axis, length, str(folder / "loss.csv"), str(folder / "raman.dat"), CORE, APERTURE, 1e30, 0.0, 0.18, 1e-5, density,
            str(folder / "sections.dat"), rate, 64, [979e-9, 981e-9], str(folder / "sellmeier.dat"), bounds, lifetime=C["lifetime"],
        )
    if geometry == "course":
        for name, value in (("mode_area", C["area"]), ("overlaps", 1.0)):
            for wave in ("pump_", "signal_"):
                setattr(fibre, wave + name, np.full_like(getattr(fibre, wave + name), value))
        fibre._precalculate_propagation_values()
    fibre.verbose = False
    return axis, rate, fibre


def pylaserpulse(pump, signal, length, *, finer=1, ase=False, seed=None, **options):
    """Pump and signal powers at the end of the fibre, and the native objects."""
    axis, rate, fibre = doped_fibre(length, pump, **options)
    light = pulse.pulse(1e-13, [1.0, 0.0], "Gauss", rate, axis)
    light.field = np.stack((np.full(axis.points, np.sqrt(2 * signal), dtype=complex), np.zeros(axis.points, dtype=complex)))
    if not ase:
        light.ASE_scaling = fibre.pump.ASE_scaling = 0.0
        if fibre.boundary_value_solver:
            fibre.counter_pump.ASE_scaling = 0.0
    if fibre.boundary_value_solver:
        fibre.num_steps *= finer
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        light = fibre.propagate(light)
    finally:
        np.random.set_state(state)
    left = float(np.sum(fibre.pump.propagated_spectrum) * np.ravel(fibre.pump.dOmega)[0] * rate)
    return left, float(np.sum(np.mean(abs(light.field) ** 2, axis=1))) / 2, fibre, light


def own_geometry(fibre):
    """Overlap x mode area / core area of the port, for pump and signal: 1 for both when photons are conserved."""
    core = np.pi * (CORE / 2) ** 2
    middle = fibre.pump.midpoint
    return np.array([fibre.pump_overlaps[middle] * fibre.pump_mode_area[middle], fibre.signal_overlaps[0] * fibre.signal_mode_area_shift[0]]) / core


def own_exact(fibre, pump, signal, length, conserved=False):
    """Exact answer for the overlaps of the port and its two mode areas, or one doped area (``conserved``)."""
    ratio = np.ones(2) if conserved else own_geometry(fibre)
    core, middle = np.pi * (CORE / 2) ** 2, fibre.pump.midpoint
    overlap = np.array([fibre.pump_overlaps[middle], fibre.signal_overlaps[0]])
    scale = SCALE * ratio * core / C["area"]
    return es.two_level_output([pump, signal], scale, overlap * [ALPHA, GAIN], overlap * [0, GAIN], length)[0]


def cornell_noise(steps, points=512, length=5.0, seed=3):
    """Spontaneous emission over n_sp (G-1) h nu, one polarisation: forward power array, then the scalar field.

    Pump sections in the ratio 3 to 1 and a pump far above saturation hold three ions out of four excited.
    """
    sections = (C["pump_section"], C["pump_section"] / 3)
    out = cornell(10.0, 1e-12, length, steps, points=points, ase=True, seed=seed, pump_sections=sections)[3]
    offset = np.fft.fftshift(np.fft.fftfreq(points, 1.0)) * 1e12
    wanted = es.spontaneous_photons(0.75, GAIN, GAIN, length) * es.PLANCK * (es.LIGHT / C["signal_wavelength"] + offset)  # W/Hz
    density = abs(np.fft.fftshift(np.fft.ifft(out["fields"][:, 0, -1]))) ** 2 * points * 1e-12  # W/Hz, 1 ps samples
    free = np.arange(points) != points // 2  # the carrier is the seed
    return np.mean(out["Power"]["ASE"]["forward"][:, 0, -1] * 1e-12 / wanted), np.mean((density / wanted)[free])


def pylaserpulse_noise(finer=1, length=2.0, seed=4):
    """Photons per mode and polarisation over n_sp (G-1), all ions excited; also the number of modes averaged."""
    _, _, fibre, light = pylaserpulse(10.0, 1e-15, length, ase=True, seed=seed, finer=finer, window=5e-12)
    axis = fibre.grid
    photons = abs(np.fft.fft(light.field, axis=-1)) ** 2 * axis.dt / axis.points / axis.energy_window_shift
    doped = (fibre.signal_emission_cs > 0.99 * C["signal_section"]) & (np.arange(axis.points) != 0)
    return np.mean(photons[:, doped]) / es.spontaneous_photons(1.0, GAIN, GAIN, length), 2 * np.count_nonzero(doped)


def settled(coarse, fine):
    """Limit of a first-order method from two runs, the second with half the step."""
    return 2 * np.asarray(fine) - np.asarray(coarse)


def pylaserpulse_depletion(gain, small=1e-4, log_gain=2.0, steps=2000):
    """A flat 2.5 ps pulse holding ``small`` saturation energies, gain e^2 at its front, through the time-domain gain.

    Returns the fractions of saturation energy ahead of two instants and the power gain found there.
    """
    axis, _, fibre = doped_fibre(1.0, 0.05, window=8e-12)
    saturation = es.PLANCK * es.LIGHT / C["signal_wavelength"] * C["area"] / (2 * C["signal_section"])  # both sections are equal
    shape = np.exp(-((axis.time_window / 1.5e-12) ** 8))
    entering = small * saturation * shape / (shape.sum() * axis.dt)
    spectrum = np.fft.fft(np.stack((np.sqrt(entering) + 0j, 0j * entering)))
    for _ in range(steps):
        spectrum = fibre._Euler_approximate_mixed_domain_gain_field(spectrum, log_gain / gain / steps, np.full(axis.points, gain))
    leaving = np.sum(abs(np.fft.ifft(spectrum)) ** 2, axis=0) / entering
    seen = [np.argmin(abs(axis.time_window - t)) for t in (-1.2e-12, 1.2e-12)]
    return (np.cumsum(entering) * axis.dt / saturation)[seen], leaving[seen]


# ------------------------------------------------------------- files for the owner
def _series(x, y, name, colour, dash=False):
    return {"name": name, "x": [float(f"{v:.6g}") for v in x], "y": [float(f"{v:.6g}") for v in y], "c": colour, "dash": dash}


def _dots(points, name, colour, shape):
    return {"name": name, "pts": [[float(f"{x:.6g}"), float(f"{y:.6g}"), name] for x, y in points], "c": colour, "shape": shape}


def _decibels(ratio):
    return 10 * np.log10(ratio)


def outputs():
    """Everything verifier_erbium.m reads.  Rows: pump and signal in (W), length (m), then pump and signal out, coarse and half step."""
    found = {"steps_note": "each code with one step, then half of it"}
    z = np.arange(0.0, 11.0, 2.0)
    powers = np.array([5e-3, 20e-3, 50e-3, 100e-3])
    runs = np.array([[cornell(p, 0.0, 10.0, n, 5)[1] for n in (250, 500)] for p in powers])
    found.update(pump_z=z, pump_in=powers, pump_cornell=runs)
    pairs = lambda call, cases: np.array([[*case, *np.ravel([call(*case, k) for k in (1, 2)])] for case in cases])

    def by_cornell(pump, signal, length, k):
        _, left, out, _ = cornell(pump, signal, length, int(100 * length) * k)
        return left[-1], out[-1]

    found["pump_pylaserpulse"] = pairs(lambda p, s, x, k: pylaserpulse(p, s, x, finer=k)[:2], [(20e-3, 1e-15, 4.0), (50e-3, 1e-15, 6.0)])
    weak = [(20e-3, 1e-12, 4.0), (100e-3, 1e-12, 4.0)]
    strong = [(100e-3, 1e-6, 10.0), (50e-3, 1e-3, 6.0)]
    found["weak_cornell"], found["strong_cornell"] = pairs(by_cornell, weak), pairs(by_cornell, strong)
    call = lambda p, s, x, k: pylaserpulse(p, s, x, finer=k)[:2]
    found["weak_pylaserpulse"], found["strong_pylaserpulse"] = pairs(call, weak[:1]), pairs(call, strong[1:])
    found["route_pylaserpulse"] = pairs(lambda p, s, x, k: pylaserpulse(p, s, x, both_ways=False)[:2], [(50e-3, 1e-6, 2.0), (50e-3, 1e-6, 8.0)])
    found["default_cornell"] = np.array([[50e-3, 1e-6, 5.0, *(cornell(50e-3, 1e-6, 5.0, 10, adaptive=True)[k][-1] for k in (1, 2))]])
    left, out, fibre, _ = pylaserpulse(100e-3, 1e-3, 10.0, geometry="own")
    middle = fibre.pump.midpoint
    found["own"] = [100e-3, 1e-3, 10.0, left, out]
    found["own_overlap"] = [fibre.pump_overlaps[middle], fibre.signal_overlaps[0]]
    found["own_area"] = [fibre.pump_mode_area[middle], fibre.signal_mode_area_shift[0]]
    found["core"] = CORE
    t = (np.arange(1024) - 512) * 0.05
    field, energy = 10 * np.exp(-(t**2) / 2), lambda a: float(np.sum(abs(a) ** 2) * 0.05e-12)
    found["saturated"] = [2.3, 4.0, 1e-9, energy(field), *(energy(cornell_saturated(field, 0.05, 4.0, 2.3, 4e-6, 1e-9, 4.0 / n)) for n in (200, 400))]
    found["noise_cornell_array"] = [cornell_noise(n, points=16)[0] * es.spontaneous_photons(0.75, GAIN, GAIN, 5.0) for n in (200, 400)]
    found["noise_cornell_field"] = cornell_noise(80)[1] * es.spontaneous_photons(0.75, GAIN, GAIN, 5.0)
    found["noise_pylaserpulse"] = np.mean([pylaserpulse_noise(2, seed=n)[0] for n in range(8)]) * es.spontaneous_photons(1.0, GAIN, GAIN, 2.0)
    found["depletion"] = np.array([[g, *np.ravel(pylaserpulse_depletion(g))] for g in (1.0, 20.0)])
    return found


def charts(found):
    """[C] fig. 2.5, 2.8 and 2.11: exact curves as lines, ports as dots."""
    z = np.linspace(0, 10, 201)
    settle = lambda rows: 2 * rows[..., 1, :] - rows[..., 0, :]
    pump_lines = [_series(z, 1e3 * es.pump_alone(z, p, PUMP_SAT, ALPHA), f"exact, {1e3 * p:.0f} mW", c) for c, p in enumerate(found["pump_in"])]
    pump_dots = [_dots(list(zip(found["pump_z"], 1e3 * row)), "Cornell", c, "o") for c, row in enumerate(settle(found["pump_cornell"]))]
    for row in found["pump_pylaserpulse"]:
        pump_dots.append(_dots([(row[2], 1e3 * (2 * row[5] - row[3]))], "pyLaserPulse", int(np.argmin(abs(found["pump_in"] - row[0]))), "s"))
    gain = lambda p, x: _decibels(exact(p, 1e-6, x)[1] / 1e-6)
    gain_lines, gain_dots = [], []
    for c, p in enumerate((5e-3, 10e-3, 20e-3, 50e-3)):
        gain_lines.append(_series(z, [gain(p, x) for x in z], f"exact, {1e3 * p:.0f} mW", c))
        out = settled(*(_decibels(cornell(p, 1e-6, 10.0, n, 5)[2] / 1e-6) for n in (400, 800)))
        gain_dots.append(_dots(list(zip(np.arange(0, 11, 2), out)), "Cornell", c, "o"))
    gain_dots.append(_dots([(x, _decibels(pylaserpulse(50e-3, 1e-6, x)[1] / 1e-6)) for x in (3.0, 7.0)], "pyLaserPulse, pas fixe", 3, "s"))
    gain_dots.append(_dots([(x, _decibels(pylaserpulse(50e-3, 1e-6, x, both_ways=False)[1] / 1e-6)) for x in (3.0, 5.0, 7.0, 9.0)], "pyLaserPulse, pompe avant seule", 3, "x"))
    signals = np.linspace(0.1, 10, 100)
    share = lambda out, p, s: out / (p + s)
    limit = es.quantum_limit(C["pump_wavelength"], C["signal_wavelength"])
    ratio_lines, ratio_dots = [_series([0, 10], [limit] * 2, "limite quantique", 3, True)], []
    for c, p in enumerate((20e-3, 50e-3, 100e-3)):
        ratio_lines.append(_series(signals, [share(exact(p, 1e-3 * s, 10.0)[1], p, 1e-3 * s) for s in signals], f"exact, {1e3 * p:.0f} mW", c))
        ratio_dots.append(_dots([(1e3 * s, share(cornell(p, s, 10.0, 500)[2][-1], p, s)) for s in (1e-3, 4e-3, 8e-3)], "Cornell", c, "o"))
    ratio_dots.append(_dots([(1e3 * s, share(pylaserpulse(100e-3, s, 10.0, geometry="own")[1], 100e-3, s)) for s in (1e-3, 4e-3, 8e-3)], "pyLaserPulse, cœur 2,9 µm", 2, "x"))
    axis = lambda label, lo, hi: {"label": label, "lo": lo, "hi": hi, "log": False}
    return {"charts": [
        {"title": "Pompe seule dans la fibre dopée", "x": axis("position z (m)", 0, 10), "y": axis("puissance de pompe (mW)", 0, 100), "lines": pump_lines,
         "dots": pump_dots, "note": "Figure 2.5 du cours. Traits : fonction de Lambert. Points : codes, ramenés à un pas nul."},
        {"title": "Gain selon la longueur, signal de 1 µW", "x": axis("longueur L (m)", 0, 10), "y": axis("gain (dB)", -30, 50), "lines": gain_lines,
         "dots": gain_dots, "note": "Figure 2.8 du cours. Croix : pyLaserPulse sans pompe arrière, dont le pas s'allonge sans limite."},
        {"title": "Part de la lumière entrée rendue au signal, 10 m", "x": axis("signal à l'entrée (mW)", 0, 10), "y": axis("Ps(L) / (Pp(0) + Ps(0))", 0, 1.1), "lines": ratio_lines,
         "dots": ratio_dots, "note": "Figure 2.11 du cours, dont l'axe imprime Ps(L)/Pp(0). Croix : autre fibre, 100 mW ; pyLaserPulse y dépasse la limite quantique, qui vaut pour toute fibre."},
    ]}


def main(folder):
    from scipy.io import savemat

    folder = Path(folder)
    found = outputs()
    savemat(folder / "erbium.mat", found, do_compression=True)
    text = json.dumps(charts(found), ensure_ascii=False, separators=(",", ":"))
    (folder / "erbium.json").write_text(text, encoding="utf-8")
    print("written:", folder / "erbium.mat", folder / "erbium.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
