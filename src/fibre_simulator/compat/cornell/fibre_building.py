"""CPU ports of Cornell MMTools BuildFiber: modes, dispersion, overlap tensors.

The two native scripts become functions whose keyword defaults are the literals
of their header.  ``root`` stands for MATLAB's current folder; every path starts
at ``root/Fibers``.  No commercial fibre is named or tabulated here: the caller
supplies the catalogue.
"""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import blas, lapack
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from .beam_metrics import calcMFD
from .fibre_profiles import build_GRIN, build_step
from .materials import Sellmeier_coefficients as _algorithm_coefficients


# --------------------------------------------------------------------------
# Octave text and arithmetic conventions


def _round(value):
    """Round half away from zero."""

    value = float(value)
    if not math.isfinite(value):
        return value
    whole = math.floor(abs(value))
    if abs(value) - whole >= 0.5:
        whole += 1
    return math.copysign(whole, value)


def _num2str(value):
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    digits = 0 if value == 0 else math.floor(math.log10(abs(value)))
    if digits > 15 or value != math.trunc(value):
        return f"{value:.{min(max(digits + 5, 5), 16)}g}"
    return f"{value:.0f}"


def _integer_text(value, width=0):
    """Octave's ``%u``/``%d`` of a double: ``%g`` when it is not an integer."""

    value = float(value)
    if math.isnan(value):
        text = "NaN"
    elif math.isinf(value):
        text = "Inf" if value > 0 else "-Inf"
    elif value == math.trunc(value) and abs(value) < 2.0**63:
        text = str(int(value))
    else:
        text = f"{value:g}"
    return text.rjust(width)


def _sum_sum(page):
    """Column sums, then their sum, each accumulated in storage order."""

    if page.size == 0:
        return page.dtype.type(0)
    return np.cumsum(np.cumsum(page, axis=0)[-1])[-1]


def _ordered_mean(values):
    if values.size == 0:
        return np.float64(np.nan)
    return np.cumsum(values)[-1] / values.size


def _linspace(first, last, count):
    """Octave 8's linspace, filled symmetrically from both ends."""

    values = np.empty(count)
    values[0] = first
    values[-1] = last
    step = (last - first) / (count - 1)
    half = np.arange(1, (count + 1) // 2)
    values[half] = first + half * step
    values[count - 1 - half] = last - half * step
    if count % 2 == 1 and count > 2:
        middle = count // 2
        values[middle] = 0.0 if first == -last else (first + last) / 2
    return values


def _whole(value, name):
    number = float(np.asarray(value).item())
    if number != math.trunc(number):
        raise IndexError(f"{name} must be an integer")
    return int(number)


def _mode_list(modes_used):
    return [
        _whole(value, "modes_used")
        for value in np.asarray(modes_used).ravel(order="F")
    ]


def _write(path, **variables):
    savemat(str(path) + ".mat", variables, do_compression=False)


def _read(path, name):
    return loadmat(str(path) + ".mat", variable_names=[name])[name]


def _narrowed(value):
    """Octave stores an element of a complex list as real when it is real."""

    return value.real if value.imag == 0 else value


def _real_if_real(values):
    """Octave drops the imaginary part of an array when all of it is zero."""

    if np.iscomplexobj(values) and not np.any(values.imag):
        return values.real
    return values


def _by_part(function, values):
    """Apply a real function to each part, as Octave does with real factors."""

    if np.isrealobj(values):
        return function(values)
    real, imaginary = function(values.real), function(values.imag)
    result = np.empty(real.shape, dtype=complex)
    result.real, result.imag = real, imaginary
    return result


def _mode_folder(root, folder_name):
    if folder_name is None:
        raise ValueError("folder_name is required: no default fibre is shipped")
    return Path(root) / "Fibers" / folder_name


# --------------------------------------------------------------------------
# helpers/


def Sellmeier_coefficients(material):
    """BuildFiber's table: the algorithm one plus the ``fused silica`` label."""

    if isinstance(material, str) and material == "fused silica":
        material = "silica"
    return _algorithm_coefficients(material)


def fiber_collections(fiber, lambda0, catalogue):
    """Look one exact label up and name its folder.

    ``catalogue`` maps a label to ``fiber_type``, ``core_diameter``,
    ``clad_diameter``, ``core_NA``, ``clad_NA`` and, for graded-index fibres,
    ``alpha``.
    """

    if fiber not in catalogue:
        raise LookupError(f"'fiber_type' undefined: no fibre named {fiber!r}")
    entry = catalogue[fiber]
    return (
        entry["fiber_type"],
        entry["core_diameter"],
        entry["clad_diameter"],
        entry["core_NA"],
        entry["clad_NA"],
        f"{fiber}_wavelength{_integer_text(lambda0 * 1e9, 4)}nm",
        entry.get("alpha", 0),
    )


def _padded(spacing, count):
    values = np.asarray(spacing).ravel(order="F")
    if values.size == 1:
        return np.full(count + 2, values[0])
    return np.concatenate((values[:1], values, values[-1:]))


def _weighted_pair(step, near, far, centre, eps_near, eps_far):
    """Semivectorial weight towards ``near``; ``far`` is the opposite side."""

    toward = step * (centre - eps_far) + 2 * far * eps_far
    away = step * (centre - eps_near) + 2 * near * eps_near
    return (
        8
        * toward
        * eps_near
        / (
            away * (step**2 * (centre - eps_far) + 4 * far**2 * eps_far)
            + toward * (step**2 * (centre - eps_near) + 4 * near**2 * eps_near)
        )
    )


def _build_operator(wavelength, dx, dy, eps, boundary, field):
    """Assemble the native five-point matrix, before symmetrisation."""

    eps = np.asarray(eps)
    nx, ny = eps.shape
    ring = np.pad(eps, 1, mode="edge")
    k = 2 * np.pi / wavelength
    dx = _padded(dx, nx)
    dy = _padded(dy, ny)
    rows = np.ones(nx)
    columns = np.ones(ny)

    def flat(values):
        return np.asarray(values).ravel(order="F")

    n = flat(np.outer(rows, dy[2 : ny + 2] + dy[1 : ny + 1]) / 2)
    s = flat(np.outer(rows, dy[0:ny] + dy[1 : ny + 1]) / 2)
    e = flat(np.outer((dx[2 : nx + 2] + dx[1 : nx + 1]) / 2, columns))
    w = flat(np.outer((dx[0:nx] + dx[1 : nx + 1]) / 2, columns))
    p = flat(np.outer(dx[1 : nx + 1], columns))
    q = flat(np.outer(rows, dy[1 : ny + 1]))
    en = flat(ring[1:-1, 2:])
    es = flat(ring[1:-1, :-2])
    ee = flat(ring[2:, 1:-1])
    ew = flat(ring[:-2, 1:-1])
    ep = flat(eps)

    model = str(field).lower()
    if model not in ("ex", "ey", "scalar"):
        raise ValueError("'ap' undefined: field must be 'EX', 'EY' or 'scalar'")
    a_north = 2 / n / (n + s)
    a_south = 2 / s / (n + s)
    a_east = 2 / e / (e + w)
    a_west = 2 / w / (e + w)
    if model == "ex":
        a_east = _weighted_pair(p, e, w, ep, ee, ew)
        a_west = _weighted_pair(p, w, e, ep, ew, ee)
        centre = (
            ep * k**2 - a_north - a_south - a_east * ep / ee - a_west * ep / ew
        )
    elif model == "ey":
        a_north = _weighted_pair(q, n, s, ep, en, es)
        a_south = _weighted_pair(q, s, n, ep, es, en)
        centre = (
            ep * k**2 - a_north * ep / en - a_south * ep / es - a_east - a_west
        )
    else:
        centre = ep * k**2 - a_north - a_south - a_east - a_west

    index = np.arange(nx * ny).reshape((nx, ny), order="F")
    conditions = str(boundary).upper()
    if len(conditions) < 4:
        raise IndexError("boundary must hold four letters")
    for edge, weight, condition in (
        (index[:, -1], a_north, conditions[0]),
        (index[:, 0], a_south, conditions[1]),
        (index[-1, :], a_east, conditions[2]),
        (index[0, :], a_west, conditions[3]),
    ):
        if condition == "S":
            centre[edge] = centre[edge] + weight[edge]
        elif condition == "A":
            centre[edge] = centre[edge] - weight[edge]

    everywhere = flat(index)
    north = flat(index[:, 1:])
    south = flat(index[:, :-1])
    east = flat(index[1:, :])
    west = flat(index[:-1, :])
    return coo_matrix(
        (
            np.concatenate(
                (centre, a_east[west], a_west[east], a_north[south], a_south[north])
            ),
            (
                np.concatenate((everywhere, west, east, south, north)),
                np.concatenate((everywhere, east, west, north, south)),
            ),
        ),
        shape=(nx * ny, nx * ny),
    ).tocsc()


def _symmetric_problem(wavelength, guess, dx, dy, eps, boundary, field):
    """Return the matrix and the shift that the source hands to ``eigs``."""

    operator = _build_operator(wavelength, dx, dy, eps, boundary, field)
    # The adjoint also erases any imaginary part of the diagonal.
    operator = ((operator + operator.conj().T) / 2).tocsc()
    if np.iscomplexobj(operator.data) and not np.any(operator.data.imag):
        operator = operator.real
    return operator, (2 * np.pi * guess / wavelength) ** 2


def svmodes(wavelength, guess, nmodes, dx, dy, eps, boundary, field):
    """Solve Cornell's symmetrised finite-difference mode problem."""

    nmodes = _whole(nmodes, "nmodes")
    operator, shift = _symmetric_problem(
        wavelength, guess, dx, dy, eps, boundary, field
    )
    size = operator.shape[0]
    if nmodes > size:
        raise ValueError(
            f"requested number of eigenvalues K ({nmodes}) exceeds available "
            f"eigenvalues ({size})"
        )
    if not np.all(np.isfinite(operator.data)):
        raise RuntimeError("the mode matrix holds non-finite values")
    if nmodes < 1:
        raise ValueError("invalid number of eigenvalues to extract")
    if 2 * nmodes >= size:
        # Octave's dense path sorts by distance to the shift instead.
        eigenvalues, vectors = np.linalg.eigh(operator.toarray())
        order = np.argsort(np.abs(eigenvalues - shift), kind="stable")[:nmodes]
    else:
        eigenvalues, vectors = eigsh(
            operator, k=nmodes, sigma=shift, tol=1e-20,
            v0=np.random.random(size),
        )
        order = np.argsort(-eigenvalues, kind="stable")
    vectors = vectors[:, order]
    phi = (vectors / np.max(np.abs(vectors), axis=0)).reshape(
        np.shape(eps) + (nmodes,), order="F"
    )
    return phi, wavelength * np.emath.sqrt(eigenvalues[order]) / (2 * np.pi)


def _ascending_grid(Nf, lambda0, freq_range):
    c = 2.99792458e-4  # m/ps
    frequencies = _linspace(
        c / lambda0 - freq_range / 2, c / lambda0 + freq_range / 2, Nf
    )
    return frequencies, c / frequencies * 1e6


def _transposed_product(q, y):
    """Octave's ``q'*y``: a dot product when ``q`` holds a single column."""

    if q.shape[1] == 1:
        return np.array([blas.ddot(q[:, 0], y)])
    return blas.dgemv(1.0, q, y, trans=1)


def _triangular_solution(r, right):
    """Octave's ``r \\ b``: a plain quotient when ``r`` is a scalar."""

    if r.shape[0] == 1:
        return right / r[0, 0]
    return lapack.dtrtrs(r, right)[0]


def _centred_polyfit(x, y, degree):
    """Octave 8.4.0 ``[p, ~, mu] = polyfit(x, y, degree)``."""

    count = x.size
    mean = _ordered_mean(x)
    offset = x - mean
    deviation = np.sqrt(np.cumsum(offset * offset)[-1] / (count - 1))
    x = (x - mean) / deviation
    kept = degree + 1
    if degree >= count:
        warnings.warn(
            "polyfit: degree of polynomial N is >= number of data points; "
            "solution is not unique",
            RuntimeWarning,
            stacklevel=2,
        )
        kept = count
    vandermonde = np.zeros((count, kept), order="F")
    power = np.ones(count)
    for column in range(kept - 1, -1, -1):
        vandermonde[:, column] = power
        power = power * x
    work = int(lapack.dgeqp3(vandermonde, lwork=-1)[3][0])
    packed, pivots, tau, _, _ = lapack.dgeqp3(vandermonde, lwork=work)
    work = int(lapack.dorgqr(packed, tau, lwork=-1)[1][0])
    q, _, _ = lapack.dorgqr(packed, tau, lwork=work)
    # One column for a real y, two for a complex one: its parts never mix.
    parts = (y.real, y.imag) if np.iscomplexobj(y) else (y,)
    right = np.stack([_transposed_product(q, part) for part in parts], axis=1)
    solution = _triangular_solution(
        np.triu(packed[:kept]), np.asfortranarray(right)
    )
    coefficients = np.zeros((degree + 1, len(parts)))
    coefficients[degree + 1 - kept + (pivots - 1)] = solution
    return coefficients, mean, deviation


def _polyval(coefficients, x):
    if len(coefficients) == 0:
        return np.zeros(coefficients.shape[1:])
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * x + coefficient
    return value


def _store_parts(target, parts):
    """Put one real value, or a real and an imaginary one, in a complex cell."""

    target.real = parts[0]
    target.imag = parts[1] if len(parts) == 2 else 0


def calc_dispersion(
    modes_used,
    folder_name,
    Nf,
    lambda0,
    freq_range,
    bandwidth,
    polynomial_fit_order,
    num_disp_orders,
    *,
    root=".",
):
    """Turn the stored effective indices into ``betas`` and store them."""

    folder = _mode_folder(root, folder_name)
    Nf = _whole(Nf, "Nf")
    if Nf == 1 or freq_range == 0:
        raise ValueError(
            "Cannot calculate dispersion with only one frequency point"
        )
    frequencies, wavelengths = _ascending_grid(Nf, lambda0, freq_range)
    modes = _mode_list(modes_used)
    n_calc = np.zeros((Nf, len(modes)), dtype=complex)
    for row, wavelength in enumerate(wavelengths):
        label = _integer_text(_round(wavelength * 10000))
        for column, mode in enumerate(modes):
            n_calc[row, column] = _read(
                folder / f"mode{mode}wavelength{label}", "neff"
            ).item()

    c = 2.99792458e-4
    w = 2 * np.pi * frequencies
    n_calc = _real_if_real(n_calc)
    beta_f = _by_part(lambda part: part * w[:, None] / c, n_calc)
    result = {"n_calc": n_calc, "f": frequencies, "w": w, "betas": None}
    if bandwidth == "narrowband":
        w_dispersion = 2 * np.pi * c / lambda0
        betas = np.zeros((num_disp_orders + 1, len(modes)), dtype=complex)
        for column in range(len(modes)):
            fit, mean, deviation = _centred_polyfit(
                w, _real_if_real(beta_f[:, column]), polynomial_fit_order
            )
            where = (w_dispersion - mean) / deviation
            _store_parts(betas[0:1, column], _polyval(fit, where) / 1000)
            for order in range(1, num_disp_orders + 1):
                remaining = max(0, polynomial_fit_order - (order - 1))
                factors = np.arange(remaining, 0, -1) / deviation
                fit = factors[:, None] * fit[:remaining]
                _store_parts(
                    betas[order : order + 1, column],
                    _polyval(fit, where) * 1000.0**order / 1000,
                )
        betas = _real_if_real(betas)
        _write(folder / "betas", betas=betas)
        result["betas"] = betas
    elif bandwidth == "broadband":
        _write(folder / "betas", betas=beta_f, f=frequencies[:, None])
        result["betas"] = beta_f
    # Any other word stores nothing and says nothing, as in the source.
    return result


def _segments(total, page_bytes, available_memory):
    """Native split of the element list, including its overshoot."""

    if available_memory is None:
        return [(0, total)]
    planned = available_memory / 3
    count = math.ceil(page_bytes * total / planned)
    each = math.ceil(total / count)
    sizes = [each] * (count - 1) + [total - each * (count - 1)]
    edges = np.concatenate(([0], np.cumsum(sizes)))
    for first, last in zip(edges[:-1], edges[1:]):
        if first < last and last > total:
            raise IndexError(f"index ({last}): out of bound {total}")
    return [(int(first), int(last)) for first, last in zip(edges[:-1], edges[1:])]


def calc_SRSK_tensors(
    modes_used, Nx, gpu_yes, folder_name, lambda0, *, root=".",
    available_memory=None,
):
    """Compute and store the overlap tensor of the central-label modes."""

    if gpu_yes:
        raise NotImplementedError("The native GPU branch is not ported")
    folder = _mode_folder(root, folder_name)
    modes = _mode_list(modes_used)
    count = len(modes)
    Nx = _whole(Nx, "Nx")
    label = _num2str(_round(lambda0 * 1e10))
    fields = np.zeros((Nx, Nx, count), order="F")
    norms = np.zeros(count)
    for position, mode in enumerate(modes):
        name = folder / f"mode{mode}wavelength{label}"
        phi = _read(name, "phi")
        if np.iscomplexobj(phi):
            raise NotImplementedError("complex mode profiles are not ported")
        if phi.shape != (Nx, Nx):
            raise ValueError("stored mode size differs from Nx")
        fields[:, :, position] = phi
        norms[position] = np.sqrt(_sum_sum(np.abs(phi) ** 2))
        if norms[position] == 0:
            norms[position] = 1
    x = _read(name, "x").ravel(order="F")
    dx = (x[1] - x[0]) * 1e-6

    SR = np.zeros(count**4)
    for first, last in _segments(count**4, Nx**2 * 8, available_memory):
        for element in range(first, last):
            m1, m2, m3, m4 = np.unravel_index(element, (count,) * 4, order="F")
            SR[element] = _sum_sum(
                fields[:, :, m1]
                * fields[:, :, m2]
                * fields[:, :, m3]
                * fields[:, :, m4]
            ) / (norms[m1] * norms[m2] * norms[m3] * norms[m4])
    SR = SR / dx**2

    with np.errstate(invalid="ignore"):
        small = np.abs(SR) < np.fmax.reduce(np.abs(SR)) / 1e5
    SR[small] = 0
    SR = SR.reshape((count,) * 4, order="F")
    first = SR[0, 0, 0, 0]
    Aeff = np.float64(np.nan) if first == 0 else 1 / first
    # MATLAB drops trailing dimensions of one: a single mode stores a scalar.
    _write(
        folder / f"S_tensors_{count}modes",
        SR=SR if count > 1 else SR.reshape(1, 1),
        Aeff=Aeff,
    )
    return {
        "SR": SR,
        "Aeff": Aeff,
        "norms": norms,
        "dx": dx,
        "nonzero_count": int(SR.size - np.count_nonzero(small)),
    }


def delete_modeprofiles(
    modes_used, folder_name, Nf, lambda0, freq_range, *, root="."
):
    """Delete the stored modes of the frequency grid; return their names.

    The source means to keep the central wavelength but compares micrometres
    with nanometres, so an odd ``Nf`` loses the central file as well.
    """

    folder = _mode_folder(root, folder_name)
    Nf = _whole(Nf, "Nf")
    if Nf == 1 or freq_range == 0:
        Nf = 1
        freq_range = 0
    if Nf == 1:
        # linspace(a, b, 1) returns b.
        wavelengths = np.asarray(
            [2.99792458e-4 / (2.99792458e-4 / lambda0 + freq_range / 2) * 1e6]
        )
    else:
        _, wavelengths = _ascending_grid(Nf, lambda0, freq_range)
    deleted = []
    for wavelength in wavelengths:
        if wavelength != lambda0 * 1e9:
            for mode in _mode_list(modes_used):
                label = _num2str(_round(wavelength * 10000))
                path = folder / f"mode{mode}wavelength{label}.mat"
                if path.is_file():
                    path.unlink()
                    deleted.append(path.name)
    return deleted


# --------------------------------------------------------------------------
# solve_for_modes.m


def _profile(fiber_type, Nx, spatial_window, core_radius, clad_radius, n, alpha):
    if fiber_type == "step":
        return build_step(Nx, spatial_window, core_radius, clad_radius, n)
    if fiber_type == "GRIN":
        return build_GRIN(Nx, spatial_window, core_radius, clad_radius, n, alpha)
    raise ValueError(f"'build_{fiber_type}' undefined")


def _normalised(phi, dx):
    return phi / np.sqrt(_sum_sum(np.abs(phi) ** 2)) / dx


def _is_rotated_copy(phi, previous, dx):
    """Intensities equal after a quarter turn, to one per cent of the power."""

    rotated = np.rot90(np.abs(_normalised(previous, dx)) ** 2)
    gap = np.abs(np.abs(_normalised(phi, dx)) ** 2 - rotated)
    return _sum_sum(gap) * dx**2 < 1e-2


def _fibre_info(
    material, fiber_type, core_NA, clad_NA, core_diameter, clad_diameter,
    boundary, field, Nx, spatial_window, alpha, save_midx,
):
    text = (
        f"Material: {material}\nFiber type: {fiber_type}\n"
        f"core NA: {core_NA:6.5f}\nclad NA: {clad_NA:6.5f}\n"
        f"core diameter: {core_diameter:6.2f}um\n"
        f"clad diameter: {clad_diameter:6.2f}um\n"
        f"boundary: {boundary}\nfield: {field}\n\n"
        f"Nx: {_integer_text(Nx)}\n"
        f"spatial_window: {_integer_text(spatial_window)}um\n\n"
    )
    if fiber_type == "GRIN":
        text += f"alpha: {alpha:6.5f}\n"
    return text + "save_midx: " + "".join(f"{m} " for m in save_midx) + "\n"


def solve_for_modes(
    *,
    Nf=10,
    wavelength0=1060e-9,
    freq_range=50,
    num_modes=1,
    include_cladding_modes=True,
    Nx=400,
    spatial_window=150,
    use_fiber_collection=True,
    fiber=None,
    catalogue=None,
    fiber_type="GRIN",
    core_diameter=10,
    clad_diameter=125,
    core_NA=0.18,
    clad_NA=0.22,
    alpha=2,
    fname_user_defined="GRIN-10_125DC_wavelength1030nm",
    material="fused silica",
    root=".",
):
    """Solve and store Cornell's fibre modes over the frequency window."""

    if use_fiber_collection:
        if fiber is None or catalogue is None:
            raise ValueError(
                "use_fiber_collection needs a fibre label and a catalogue: "
                "no product table is shipped with this port"
            )
        (
            fiber_type, core_diameter, clad_diameter, core_NA, clad_NA,
            fname_user_defined, alpha,
        ) = fiber_collections(fiber, wavelength0, catalogue)
    a, b = Sellmeier_coefficients(material)
    Nf, Nx = _whole(Nf, "Nf"), _whole(Nx, "Nx")
    num_modes = _whole(num_modes, "num_modes")

    core_radius = core_diameter / 2
    clad_radius = clad_diameter / 2
    if not fname_user_defined:
        fname_user_defined = (
            f"{fiber_type}_wavelength{_integer_text(wavelength0 * 1e9, 4)}nm"
            f"_diameter{_num2str(core_diameter)}um"
        )
    folder = _mode_folder(root, fname_user_defined)
    folder.mkdir(parents=True, exist_ok=True)

    if Nf == 1 or freq_range == 0:
        Nf = 1
        wavelengths = np.asarray([wavelength0 * 1e6])
    else:
        c = 299.792458  # um/ps
        # The native names freq_min and freq_max are swapped: f decreases.
        wavelengths = c / _linspace(
            c / wavelength0 * 1e-6 + freq_range / 2,
            c / wavelength0 * 1e-6 - freq_range / 2,
            Nf,
        )

    def indices(wavelength):
        square = wavelength**2
        terms = a * square / (square - b**2)
        n_core = np.sqrt(1 + np.cumsum(terms)[-1])
        n_clad = np.sqrt(n_core**2 - core_NA**2)
        return n_core, n_clad, np.sqrt(n_clad**2 - clad_NA**2)

    field = "EX"
    boundary = "0000"

    def solve(wavelength, count):
        epsilon, x, dx = _profile(
            fiber_type, Nx, spatial_window, core_radius, clad_radius,
            indices(wavelength), alpha,
        )
        centre = _whole(np.asarray(Nx) / 2, "Nx/2") - 1
        if centre < 0:
            raise IndexError("Nx/2 must be at least 1")
        guess = np.sqrt(epsilon[centre, centre])
        phi, neff = svmodes(
            wavelength, guess, count, float(dx), float(dx), epsilon, boundary,
            field,
        )
        return phi.copy(), neff.copy(), epsilon, x, float(dx)

    # First pass, at the shortest wavelength of the window.
    shortest = np.min(wavelengths[wavelengths > 0])
    phi1, neff1, epsilon, x, dx = solve(shortest, num_modes)
    for mode in range(num_modes):
        phi1[:, :, mode] = _normalised(phi1[:, :, mode], dx)

    for mode in range(num_modes):
        intensity = phi1[:, :, mode] ** 2
        background = _ordered_mean(
            intensity.ravel(order="F")[
                intensity.ravel(order="F") < np.max(intensity) / 1000
            ]
        )
        width_x, width_y = calcMFD(intensity, background)[:2]
        if not include_cladding_modes and (
            max(width_x.item(), width_y.item()) * dx > core_diameter * 2
        ):
            num_modes = mode
            break
    save_midx = list(range(1, num_modes + 1))

    files = []
    degenerate_list = []
    central = _num2str(_round(wavelength0 * 1e10))
    for mode in range(num_modes):
        phi = phi1[:, :, mode]
        neff = neff1[mode]
        if abs(np.max(phi)) < abs(np.min(phi)):
            phi = -phi
        if mode > 0 and abs((neff - neff1[mode - 1]) / neff) < 1e-5:
            degenerate_list[-1].append(mode)
            if _is_rotated_copy(phi, phi1[:, :, mode - 1], dx):
                phi = np.rot90(phi1[:, :, mode - 1])
            neff = neff1[mode - 1]
        else:
            degenerate_list.append([mode])
        name = f"mode{mode + 1}wavelength{central}"
        # Solved at the shortest wavelength, stored under the central one.
        _write(
            folder / name, phi=phi, neff=_narrowed(neff), x=x, epsilon=epsilon
        )
        files.append(name + ".mat")

    saved = []
    for wavelength in wavelengths:
        phi1, neff1, epsilon, x, dx = solve(wavelength, num_modes)
        for mode in range(1, num_modes):
            if abs((neff1[mode] - neff1[mode - 1]) / neff1[mode]) < 1e-5:
                if _is_rotated_copy(phi1[:, :, mode], phi1[:, :, mode - 1], dx):
                    phi1[:, :, mode] = np.rot90(phi1[:, :, mode - 1])
                neff1[mode] = neff1[mode - 1]
        for group in degenerate_list:
            neff1[group] = _ordered_mean(neff1[group])
        for mode in range(num_modes):
            phi1[:, :, mode] = _normalised(phi1[:, :, mode], dx)
        saved.append((phi1, neff1, epsilon, x))

    for wavelength, (phi1, neff1, epsilon, x) in zip(wavelengths, saved):
        label = _num2str(_round(wavelength * 10000))
        for mode in range(num_modes):
            name = f"mode{mode + 1}wavelength{label}"
            _write(
                folder / name, x=x, phi=phi1[:, :, mode], epsilon=epsilon,
                neff=_narrowed(neff1[mode]),
            )
            if name + ".mat" not in files:
                files.append(name + ".mat")

    (folder / "fiber_info.txt").write_text(
        _fibre_info(
            material, fiber_type, core_NA, clad_NA, core_diameter,
            clad_diameter, boundary, field, Nx, spatial_window, alpha,
            save_midx,
        ),
        encoding="utf-8",
    )
    return {
        "folder_name": fname_user_defined,
        "wavelength": wavelengths,
        "neff": np.asarray([entry[1] for entry in saved]),
        "save_midx": save_midx,
        "degenerate_list": [[m + 1 for m in group] for group in degenerate_list],
        "files": files,
    }


# --------------------------------------------------------------------------
# calc_fiber_parameters.m


def calc_fiber_parameters(
    *,
    folder_name=None,
    modes_used=1,
    Nx=400,
    gpu_yes=False,
    Nf=10,
    wavelength0=1060e-9,
    freq_range=50,
    bandwidth="narrowband",
    polynomial_fit_order=7,
    num_disp_orders=5,
    root=".",
):
    """Dispersion, then tensors, then deletion of the stored grid modes."""

    dispersion = calc_dispersion(
        modes_used, folder_name, Nf, wavelength0, freq_range, bandwidth,
        polynomial_fit_order, num_disp_orders, root=root,
    )
    tensors = calc_SRSK_tensors(
        modes_used, Nx, gpu_yes, folder_name, wavelength0, root=root
    )
    deleted = delete_modeprofiles(
        modes_used, folder_name, Nf, wavelength0, freq_range, root=root
    )
    return {"dispersion": dispersion, "tensors": tensors, "deleted": deleted}


__all__ = [
    "Sellmeier_coefficients",
    "calc_SRSK_tensors",
    "calc_dispersion",
    "calc_fiber_parameters",
    "delete_modeprofiles",
    "fiber_collections",
    "solve_for_modes",
    "svmodes",
]
