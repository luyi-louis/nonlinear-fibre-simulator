"""Literal port of the Judd-Ofelt tables shipped with Cornell MMTools.

``JOFA`` and ``Trp`` are by Siamak Dawazdah Emami (2015), two-clause BSD.
Contract: docs/contracts/cornell-judd-ofelt-fit.md.
The level tables are read from ``data_folder`` and never copied here.
"""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import numpy as np
from scipy import linalg
from scipy.io import loadmat

from ._late_arithmetic import total, trapezium
from ._octave_elementwise import real_power

_IONS = {
    1: ("thulium.mat", "Thulium Dope Fiber"),
    2: ("erbium.mat", "Erbium Dope Fiber"),
}


# ------------------------------- text output -------------------------------
def _number(layout, value):
    """One ``%f`` field; Octave writes ``Inf`` and ``NaN`` as text."""

    value = float(np.real(value))
    if math.isfinite(value):
        return layout % value
    width = layout[1:].split(".")[0]
    text = "NaN" if math.isnan(value) else ("Inf" if value > 0 else "-Inf")
    return f"{text:>{width}}"


def _write(output_folder, name, lines):
    if output_folder is not None:
        text = "".join(line + "\r\n" for line in lines)
        (Path(output_folder) / name).write_bytes(text.encode("latin-1"))


# ------------------------------- shared tables -------------------------------
def _text(cell):
    return str(np.asarray(cell).reshape(-1)[0])


def _ion(rare, data_folder):
    if rare not in _IONS:
        raise UnboundLocalError(f"no level table is loaded for rare = {rare}")
    file, title = _IONS[rare]
    return loadmat(Path(data_folder) / file), title


def _sellmeier(host, data_folder):
    data = loadmat(Path(data_folder) / "sellmeier.mat")
    for name, row in zip(data["material"].ravel(), data["sellmeier"]):
        if _text(name) == host:
            return np.asarray(row, dtype=float)
    raise UnboundLocalError(f"'slm' undefined: no Sellmeier row for {host!r}")


def _squared_index(slm, wavelength):
    squared = math.pow(wavelength, 2)
    return (
        slm[0] + slm[1] * squared / (squared - slm[2])
        + slm[3] * squared / (squared - slm[4])
    )


# ----------------------------------- JOFA -----------------------------------
def _bands(NBS, BSB, table):
    """Integrated absorption (1e-20 cm^2 nm) and mean wavelength (um)."""

    wavelength, section = table[:, 0], table[:, 1]
    edges = [int(edge) for edge in BSB]
    limits = [*zip(edges[: NBS - 1], edges[1:NBS]), (edges[-1], wavelength.size)]
    if len(limits) != NBS or any(
        first < 0 or last > wavelength.size for first, last in limits
    ):
        raise IndexError("a band boundary is out of the absorption table")
    sums, means = [], []
    for first, last in limits:
        x, y = wavelength[first:last], section[first:last]
        sums.append(trapezium(y, 0, x).item() * 1e24)
        means.append(total(x * y, 0).item() / total(y, 0).item() / 1000)
    return np.array(sums), np.array(means)


def _overwritten(given, computed):
    """``given(i) = computed(i)`` for the first entries, longer inputs kept."""

    given = np.ravel(given).astype(float)
    return np.concatenate((computed, given[computed.size:]))


def _inverse(matrix):
    """``inv`` of a symmetric matrix: Cholesky first, LU if that fails.

    Infinite when a pivot is exactly zero; warned below machine precision.
    """

    norm = np.max(np.sum(np.abs(matrix), axis=0))
    factor, info = linalg.lapack.dpotrf(matrix, lower=0)
    if info == 0:
        condition = linalg.lapack.dpocon(factor, norm)[0]
        half = np.triu(linalg.lapack.dpotri(factor, lower=0)[0])
        inverse = np.asfortranarray(half + np.triu(half, 1).T)
    else:
        factor, pivots, info = linalg.lapack.dgetrf(matrix)
        condition = 0.0 if info else linalg.lapack.dgecon(factor, norm)[0]
        inverse = factor if info else linalg.lapack.dgetri(factor, pivots)[0]
    if 1 + condition == 1:
        warnings.warn("matrix singular to machine precision", RuntimeWarning,
                      stacklevel=3)
    return np.full(matrix.shape, np.inf) if condition == 0 else inverse


@np.errstate(all="ignore")
def JOFA(NBS, bandsum_mode, BSB, BEL, bandsum, meanv, rare, host, *, data_folder,
         cross_section_file=None, output_folder="."):
    """Fit the three Judd-Ofelt parameters; return them and the Sellmeier row.

    ``bandsum`` is in 1e-20 cm^2 nm and ``meanv`` in um; mode 1 recomputes both
    from the absorption table cut at ``BSB``.  ``output.txt`` holds the rest.
    """

    NBS = int(NBS)
    TAGS = 2 * NBS + 1
    BSB, BEL, bandsum, meanv = (
        np.atleast_1d(np.asarray(item, dtype=float)) for item in
        (BSB, BEL, bandsum, meanv)
    )
    for item in (BSB, BEL, bandsum, meanv):
        if item.ndim > 1 and item.shape[0] > 1:
            raise NotImplementedError("only rows and scalars are ported")
    BSB, BEL, bandsum, meanv = map(np.ravel, (BSB, BEL, bandsum, meanv))
    if bandsum_mode == 1:
        source = cross_section_file or Path(data_folder) / "sigma_sa.csv"
        sums, means = _bands(NBS, BSB, np.loadtxt(source, delimiter=",", ndmin=2))
        bandsum, meanv = _overwritten(bandsum, sums), _overwritten(meanv, means)
        if NBS != BSB.size or NBS != BEL.size:
            raise UnboundLocalError(
                "error--------> number of bandsom should be the same as "
                "number or boundaries"
            )
    data, title = _ion(rare, data_folder)
    raree = np.asarray(data["raree"], dtype=float)
    rows = BEL[:NBS].astype(int) - 1
    if rows.size < NBS or rows.min() < 0 or rows.max() >= raree.shape[0]:
        raise IndexError("a band level is out of the table of the ion")
    x = np.asfortranarray(raree[rows])
    slm = _sellmeier(host, data_folder)

    squares = [_squared_index(slm, value) for value in meanv[:NBS]]
    if any(value < 0 for value in squares):
        raise NotImplementedError("an imaginary refractive index is not ported")
    N = np.sqrt(np.array(squares))
    NS = np.array([n * math.pow(3 / (math.pow(n, 2) + 2), 2) for n in N])
    NL = np.array([n * math.pow((math.pow(n, 2) + 2) / 3, 2) for n in N])
    SE = bandsum * 10.413487 * NS * TAGS / (meanv * 1000)
    omega = _inverse(np.dot(x.T, x)) @ np.dot(x.T, SE)
    ST = np.dot(x, omega)
    EA = 7.2166e-10 * NL * ST / (TAGS * real_power(meanv * 1000 * 0.0000001, 3))
    RL = 1000 * (1 / EA)
    SSUM = total(real_power(SE - ST, 2), 0).item() / np.float64(TAGS - 3)
    RMS = np.sqrt(SSUM)
    # The source takes the diagonal of the reduced elements themselves.
    SERR = np.sqrt(SSUM * np.diag(x))
    if NBS == 1:  # diag() of a row is a matrix, read down its first column
        SERR = np.array([SERR[0], 0.0, 0.0])

    names = [_text(data["layerM"].ravel()[row]) for row in rows]
    rule, long_rule = "_" * 68, "_" * 88
    lines = [
        "-" * 65 + " ", "                    Output File  ", "-" * 65 + " ",
        title + " ", "Host is :" + host + " ", "sellmeier coefficient ",
        " A= %s %6s %s %6s %s  %6s %s %6s %s " % tuple(
            item for label, value in zip(("", "B=", "C", "D=", "E="), slm)
            for item in ((label, _number("%5.2f", value)) if label
                         else (_number("%5.2f", value),))
        ),
        "   ", "                   Band sum & Mean value   ", rule + " ",
        "%9s %15s %20s %18s " % (
            "Transition", "Band Sum", "Mean Wavelength", "Refractive Index"),
    ]
    for i in range(NBS):
        lines.append("%4s %s %s %s  " % (
            names[i], _number("%18.8f", bandsum[i]),
            _number("%19.2f", meanv[i] * 1000), _number("%15.2f", N[i])))
    lines += [
        rule + " ", "AVERAGE WAVELENGTH OF TRANSITION IN nm  ",
        "INTEGRATED ABSORPTION OF MANIFOLD (BANDSUM) IN UNITS 10^-20 cm^2-nm  ",
        "   ", "   ", " " * 44 + "JOF Analysis   ", long_rule + " ",
        "%9s %10s %10s %10s %18s %15s %10s " % (
            "Transition", "U(2)", "U(4)", "U(6)", "S(Experiment)",
            "S(Theoritical)", "Life time"),
    ]
    for i in range(NBS):
        lines.append("%4s %s %s %s %s %s %s " % (
            names[i], _number("%13.5f", x[i, 0]), _number("%10.5f", x[i, 1]),
            _number("%10.5f", x[i, 2]), _number("%14.5f", SE[i]),
            _number("%14.5f", ST[i]), _number("%14.5f", RL[i])))
    if SERR.size < 3:
        raise IndexError("index (3): out of bound; value 3 out of bound 2")

    def triple(values):
        return "%12s %s %12s %s %12s %s  " % (
            "Omega(2)=", _number("%5.2f", values[0]),
            "Omega(4)=", _number("%5.2f", values[1]),
            "Omega(6)", _number("%5.2f", values[2]))

    lines += [
        long_rule + " ", "   ", "Judd-Ofelt Parameters  ", triple(omega), "   ",
        "Standard Error In Judd-Ofelt Parameters  ", triple(SERR), "   ",
        "Root Mean Square Error  ", "RMS= %s   " % _number("%5.5f", RMS),
    ]
    _write(output_folder, "output.txt", lines)
    return omega.reshape(3, 1), slm.reshape(1, -1)


# ----------------------------------- Trp -----------------------------------
# Where the squared index is negative the index is imaginary; the operations
# below round complex numbers, signs of zero included, as the source does.
def _narrow(value):
    return value.real if isinstance(value, complex) and value.imag == 0 else value


def _power(value, exponent):
    """``value.^exponent``: whole powers of a complex number are products."""

    if not isinstance(value, complex):
        return math.pow(value, exponent)
    result = value if exponent == 3 else complex(1, 0)
    return _narrow(result * (value * value))


def _scaled(value, factor):
    if isinstance(value, complex) and not isinstance(factor, complex):
        return complex(value.real * factor, value.imag * factor)
    return value * factor


def _over(value, divisor):
    if isinstance(value, complex):
        return complex(value.real / divisor, value.imag / divisor)
    return value / divisor


def _quotient(value, divisor):
    if isinstance(divisor, complex):
        return complex(value) / divisor
    return _over(value, divisor)


@np.errstate(all="ignore")
def Trp(omega, host, rare, *, data_folder, output_folder="."):
    """Write ``transition.txt``: rates, branching ratios and partial lifetimes."""

    data, _ = _ion(rare, data_folder)
    slm = _sellmeier(host, data_folder)
    omega = np.ravel(np.asarray(omega, dtype=float))
    energy = np.asarray(data["energy"], dtype=float).ravel()
    num = np.asarray(data["num"], dtype=float).ravel()
    s1, s2, s3, s4 = (
        np.asarray(data[f"s{k}"], dtype=float).ravel() for k in (1, 2, 3, 4)
    )
    names = [_text(item) for item in data["layere"].ravel()]
    lines = [
        " " * 44 + "Judd Ofelt Analysis   ", "        ",
        "%12s %16s %12s %10s %19s %13s %15s " % (
            "Transition", "Wavelength", "S(ED)", "A(ED)", "A(MD)", "BETA",
            "Life Time"),
        "_" * 103 + " ",
    ]
    count, pair = energy.size, -1
    lifetime = {}
    for i in range(count - 1):
        electric, magnetic = [0.0] * count, [0.0] * count
        strength, wavelength = [0.0] * count, [0.0] * count
        for k in range(i + 1, count):
            pair += 1
            WT = np.float64(1e7) / abs(energy[i] - energy[k])  # nm
            square = _squared_index(slm, WT / 1000)
            N = complex(0, math.sqrt(-square)) if square < 0 else math.sqrt(square)
            local = _power(_over(_power(N, 2) + 2, 3), 2)
            NL = _narrow(_scaled(N, local))
            wavelength[k] = WT
            strength[k] = s1[pair] * omega[0] + s2[pair] * omega[1] + s3[pair] * omega[2]
            electric[k] = _over(
                _scaled(_scaled(NL, 7.235432e10), strength[k] * 1e-20),
                num[i] * math.pow(WT * 0.0000001, 3),
            )
            magnetic[k] = _scaled(
                _over(_scaled(_power(N, 3), 2.697348e10), num[i] * math.pow(WT, 3)),
                s4[pair],
            )
        electric_sum, magnetic_sum = electric[0], magnetic[0]
        for k in range(1, count):
            electric_sum = electric[k] + electric_sum
            magnetic_sum = magnetic[k] + magnetic_sum
            if electric_sum != 0:  # otherwise the previous level's value stays
                lifetime[k] = _scaled(
                    _quotient(1.0, electric_sum + magnetic_sum), 1000)
        for k in range(i + 1, count):
            if k not in lifetime and k > max(lifetime, default=-1):
                raise IndexError(f"index ({k + 1}): out of bound of LIF")
            ratio = _quotient(electric[k] + magnetic[k], electric_sum + magnetic_sum)
            lines.append("%5s %1s %3s %s %s %s  %s %s %s  " % (
                names[i], "-", names[k], _number("%15.3f", wavelength[k]),
                _number("%13.3f", strength[k]), _number("%15.3f", electric[k]),
                _number("%13.3f", magnetic[k]), _number("%13.3f", ratio),
                _number("%13.3f", lifetime.get(k, 0.0))))
        lines.append("   ")
    _write(output_folder, "transition.txt", lines)


__all__ = ["JOFA", "Trp"]
