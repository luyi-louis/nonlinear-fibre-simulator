"""Calls of Cornell's Judd-Ofelt tables: shipped settings, stops, random draws.

Contract: docs/contracts/cornell-judd-ofelt-fit.md.
"""

from __future__ import annotations

import numpy as np

from .late_helper_support import GMMNLSE, call

TABLES = GMMNLSE / "Steady_state_Gain_rate_eqn" / "Judd-Ofelt theory" / "JO_matlab"
FOLDERS = (TABLES,)
HOSTS = ("YAG", "LUAG", "YSAG", "YGG", "LUGG", "GGG", "GSGG", "YSGG", "BFAP", "Q246",
         "SIO2", "SILICATE", "ZBLAN", "Y2O3", "GEO2")
# The settings written in jowin.m, modes 1 and 0.
SHIPPED = (4.0, 1.0, np.array([[0.0, 507, 1846, 3866]]),
           np.array([[8.0, 10, 11, 12]]), 0.0, 0.0, 1.0, "SIO2")
GIVEN = (6.0, 0.0, np.array([[0.0, 507, 1846, 3866]]),
         np.array([[6.0, 7, 9, 10, 11, 12]]),
         np.array([[2.865, 2.815, 10.707, 19.692, 34.82, 86.911]]),
         np.array([[3590.0, 470, 682, 789, 1192, 1708]]))
OMEGA = np.array([[7.7479, 2.5110, 0.7599]])


def judd_ofelt_calls(seeds=(20261225, 7)):
    calls = {}
    keywords = {"data_folder": str(TABLES)}

    def fit(name, *values, **extra):
        calls[name] = call("JOFA", *values, outputs=2, keywords=keywords, **extra)

    def rates(name, *values):
        calls[name] = call("Trp", *values, outputs=0, keywords=keywords)

    fit("fit_shipped", *SHIPPED)
    fit("fit_given", *GIVEN, 1.0, "SIO2")
    um = (*GIVEN[:5], GIVEN[5] / 1000)
    for host in HOSTS:
        fit(f"fit_{host}", *um, 1.0, host)
        rates(f"rates_{host}", OMEGA, host, 1.0)
        rates(f"rates_erbium_{host}", OMEGA, host, 2.0)
    fit("fit_erbium", 5.0, 0.0, 0.0, np.array([[3.0, 5, 8, 10, 12]]), um[4][:, :5],
        um[5][:, 1:], 2.0, "ZBLAN")
    fit("fit_same_row_three_times", 3.0, 0.0, 0.0, np.array([[10.0, 10, 10]]),
        um[4][:, :3], um[5][:, :3], 1.0, "SIO2")
    fit("fit_one_band", 1.0, 0.0, 0.0, 10.0, 20.0, 1.7, 1.0, "SIO2")
    fit("fit_one_sum_for_all", 4.0, 0.0, 0.0, SHIPPED[3], 20.0, um[5][:, 1:5], 1.0,
        "SIO2")
    fit("fit_mode_one_longer_input", *SHIPPED[:4], np.arange(4.0)[None], 0.0, 1.0, "SIO2")
    fit("stop_two_bands", 2.0, 0.0, 0.0, np.array([[10.0, 12]]), um[4][:, :2],
        um[5][:, :2], 1.0, "SIO2")
    fit("stop_host", *um, 1.0, "sio2")
    fit("stop_ion", *um, 3.0, "SIO2")
    fit("stop_level", *um[:3], um[3] + 1, *um[4:], 1.0, "SIO2")
    fit("stop_boundary", 4.0, 1.0, np.array([[0.0, 507, 1846, 9999]]), *SHIPPED[3:])
    fit("stop_count_of_levels", *SHIPPED[:3], um[3], *SHIPPED[4:])
    fit("stop_longer_sums", *SHIPPED[:4], np.arange(6.0)[None], *SHIPPED[5:])
    fit("refused_imaginary_index", *um[:5], um[5] * 6, 1.0, "SIO2")
    rates("rates_zero", np.zeros((1, 3)), "SIO2", 1.0)
    rates("rates_column", OMEGA.T, "SIO2", 1.0)
    rates("stop_rates_ion", OMEGA, "SIO2", 4.0)
    rates("stop_rates_host", OMEGA, "GLASS", 1.0)

    rows = {1.0: 12, 2.0: 20}
    for seed in seeds:
        generator = np.random.default_rng(seed)
        for draw in range(30):
            ion = float(generator.integers(1, 3))
            host = HOSTS[generator.integers(len(HOSTS))]
            count = int(generator.integers(3, 9))
            levels = generator.integers(1, rows[ion] + 1, (1, count)).astype(float)
            if draw % 3 == 0:
                points = int(generator.integers(5 * count, 400))
                wavelength = np.sort(generator.uniform(400, 2200, points))
                section = generator.random(points) * 1e-25
                table = "\n".join(f"{x!r},{y!r}" for x, y in
                                  zip(wavelength.tolist(), section.tolist()))
                edges = np.sort(generator.choice(
                    np.arange(1, points - 2), count - 1, replace=False))
                fit(f"draw_{seed}_{draw}_table", float(count), 1.0,
                    np.concatenate(([0.0], edges))[None], levels, 0.0, 0.0, ion, host,
                    files=[("sigma_sa.csv", table.encode())])
                calls[f"draw_{seed}_{draw}_table"]["keywords"] = {
                    **keywords, "cross_section_file": "sigma_sa.csv"}
            else:
                fit(f"draw_{seed}_{draw}_given", float(count), 0.0, 0.0, levels,
                    generator.uniform(0, 100, (1, count)),
                    generator.uniform(0.3, 3.5, (1, count)), ion, host)
            rates(f"draw_{seed}_{draw}_rates", generator.uniform(0, 10, (1, 3)), host, ion)
    return calls
