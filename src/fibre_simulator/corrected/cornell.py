"""Corrections of Cornell MMTools, applied over the faithful port ``compat.cornell``.  ps, THz, m, nm, W, nJ; A(w) = ifft A(t).

Call the functions by their module inside the ``with`` block: a name imported before keeps the port.
"""

from contextlib import contextmanager
import math
from pathlib import Path
import re

import numpy as np
from scipy.special import gamma

from . import Corrections
from ..compat import cornell as port
from ..compat.cornell import _grating_optics as optics, _octave_rounding as o
from ..compat.cornell import components, dechirping, fibre_building, judd_ofelt_fit, pulse, pulse_compressor_search, pulse_compressors
from ..compat.cornell import pulse_stretchers, rate_gain_propagation, rmc_propagation, spectral_filters, stepping
from ..compat.cornell.judd_ofelt_fit import _bands, _inverse, _ion, _number, _overwritten, _sellmeier, _squared_index, _text, _write, real_power, total

corrections = c = Corrections("cornell-mmtools")
c.declare("spatial-filter", "makes the Gaussian spatial filter half as wide as the half width asked")
c.declare("grism-phase", "gives the second grism pair a groove phase of the opposite sign")
c.declare("counter-pump", "can alternate between two states when a counter-pump is strongly depleted")
c.declare("judd-ofelt", "takes 2 N + 1, N being the number of bands, for the degeneracy 2 J + 1 of the levels")
c.declare("lyot-filter", "multiplies the field by the power transmission of the Lyot filter")
c.declare("scaled-transform", "does not divide the nonlinearity by cs when modes are randomly coupled")
c.declare("central-mode", "stores the mode of the shortest wavelength under the name of the central one")
c.declare("stretcher-gdd", "returns the GDD of the anomalous stretcher positive, and without 2 cos(theta) for Martinez")
c.declare("flat-pulses", "keeps the constants of a Gaussian for the width and energy of super-Gaussian pulses")
c.declare("flat-filter", "keeps the constant of a Gaussian for the width of a super-Gaussian filter")
c.declare("edge-filter", "applies the optical density to the field, and rejects 1 - t instead of sqrt(1 - t^2)")
c.declare("fit-errors", "takes the standard errors of the Judd-Ofelt fit from the matrix elements themselves")
c.declare("coupled-gain", "exchanges modes and planes, and stops, when Gaussian gain meets random mode coupling")
c.declare("martinez-order", "stops for the Martinez compressor of fixed separation")
c.declare("stretcher-options", "stops for the anomalous stretcher without options, or with verbose")
c.declare("central-file", "deletes the central mode file with the others")
c.declare("one-sample", "returns the pulse one sample late from remove_betans")


@contextmanager
def swap(module, **new):
    """Other helpers for the time of one call of a long function."""
    old = {name: getattr(module, name) for name in new}
    vars(module).update(new)
    try:
        yield
    finally:
        vars(module).update(old)


def over(names, module, function):
    """Replace a function in its module, and in the package if it is exported there."""
    return c.replace(names, *((owner, function) for owner in (module, port) if hasattr(owner, function)))


# ------------------------------------------------------------------- filters and pulses
@over("spatial-filter", components, "calc_filter_matrix")
def _(original):
    def matrix(profiles, x, hwhm, centre, kind):
        return original(profiles, x, 2 * hwhm if components._text(kind) == "Gaussian" else hwhm, centre, kind)  # half power at hwhm

    return matrix


@over("lyot-filter", spectral_filters, "Lyot_spectral_filter")
def _(original):
    def lyot(*a):
        apply = spectral_filters._apply_profile
        with swap(spectral_filters, _apply_profile=lambda field, T, rest: apply(field, np.sqrt(T), np.sqrt(np.maximum(rest, 0)))):
            return original(*a)

    return lyot


@over("edge-filter", spectral_filters, "edgepass_spectral_filter")
def _(original):
    def edge(kind, field, f0, wavelength, slope=0.15, verbose=False, density=4, *exponent):
        apply = spectral_filters._apply_profile
        with swap(spectral_filters, _apply_profile=lambda field, t, _: apply(field, t, np.sqrt(1 - t**2))):
            return original(kind, field, f0, wavelength, slope, verbose, density / 2, *exponent)  # 10^(-density) in power

    return edge


@over("flat-filter", spectral_filters, "gaussian_spectral_filter")
def _(original):
    def gaussian(*a):
        power = spectral_filters._power
        with swap(spectral_filters, _power=lambda detuning, n: power(detuning, n) * math.log(2) ** (1 - n / 2)):  # half power at the half width
            return original(*a)

    return gaussian


def _flat(original, energy_too):
    def build(fwhm, window, energy, modes, N, *optional):
        m = np.asarray(optional[3]).item() if len(optional) > 3 else 1
        if m != 1:
            fwhm = fwhm * math.log(2) ** (0.5 - 0.5 / m)
            if energy_too:
                energy = energy * math.sqrt(math.pi) / 2 / gamma(1 + 0.5 / m)
        return original(fwhm, window, energy, modes, N, *optional)

    return build


over("flat-pulses", pulse, "build_MMgaussian")(lambda original: _flat(original, True))
over("flat-pulses", pulse, "build_MMspectralGaussian")(lambda original: _flat(original, False))


@c.replace("one-sample", (dechirping, "_pulse_center"))
def _(original):
    return lambda At: original(At) - 1  # a delay starts at 0, an index of MATLAB at 1


# -------------------------------------------------------------- compressors, stretchers
@c.replace("grism-phase", (pulse_compressor_search, "_grism_field"))
def _(original):
    def field(pulse, kind, *a):
        *a, m = a  # only the groove phase uses m here: the angles are given
        return original(pulse, kind, *a, -m if kind == "grism2" else m)

    return field


@c.replace("grism-phase", (pulse_compressors, "_grism"))
def _(original):
    def grism(kind, separation, theta_in, wavelength, center, field_w, spacing, alpha, material, m):
        if kind == "grism1" or not separation > 0:
            return original(kind, separation, theta_in, wavelength, center, field_w, spacing, alpha, material, m)
        n, half = pulse_compressors._index(material, wavelength), alpha / 2
        beta = o.asin(m * center * 1e-9 / spacing + o.sin(theta_in)) + o.asin(pulse_compressors._index(material, center)[0] * o.sin(half)) - half
        theta2 = o.asin(m * wavelength * 1e-9 / spacing + o.sin(theta_in))
        theta3 = half + beta - theta2
        theta4 = o.asin(o.quotient(o.sin(theta3), n))
        theta5 = alpha - theta4
        last = o.asin(o.product(n, o.sin(theta5)))
        power = o.power(field_w)
        considered = (power > np.max(power) / 1e4) & (last.imag == 0) & (wavelength > 0)
        optics.reject(~considered)
        max_theta = np.max(last[considered].real)
        n, theta2, theta3, theta4, theta5, last = (pulse_compressors._keep(v, considered) for v in (n, theta2, theta3, theta4, theta5, last))
        beta = np.real(beta)
        dh = separation * (o.tan(last) * o.cos(half) - o.sin(half))
        xdh = separation * (o.tan(max_theta) * o.cos(half) - o.sin(half)) - dh
        y1 = xdh / o.cos(half)
        y2 = y1 * o.cos(theta5) / o.cos(theta4)
        y3 = np.max(y2[considered])
        on_grating = (y3 - y2) / o.cos(theta2) * o.cos(theta3)
        glass, back = y1 * o.sin(alpha) / o.cos(theta4), (y3 - y2) / o.cos(theta2) * o.sin(half + beta)
        path = separation / o.cos(last) + glass * n + back - on_grating * o.sin(theta_in)
        phase = 2 * np.pi / wavelength * path * 1e9 - m * 2 * np.pi * on_grating / spacing  # corrected: minus
        phase = np.where(considered, 2 * phase, 0)
        phase[xdh < 0] = 0
        return np.where(considered, field_w, 0), phase

    return grism


@c.replace("martinez-order", (pulse_compressors, "pulse_compressor_single"))
def _(original):
    def single(kind, separation, theta_in, wavelength0, time, field, *a):
        if kind != "Martinez" or len(a) < 2:
            return original(kind, separation, theta_in, wavelength0, time, field, *a)
        distance, theta_in, wavelength0, spacing, focal = map(optics.scalar, (separation, theta_in, wavelength0, *a[:2]))
        m = a[2] if len(a) > 2 else -1
        time, field = optics.pulse_columns(time, field)
        field_w, wavelength, _, offset = optics.centre_spectrum(time, field, wavelength0)
        if distance > 0:
            angles = optics.diffraction_angles(m * wavelength / (spacing * 1e9) + o.sin(theta_in))
            field_w, phase, *_ = optics.martinez(distance, theta_in, *angles, wavelength, field_w, spacing, focal, m)
            field_w = o.product(field_w, o.phasor(phase))
        result = optics.to_time(field_w)
        result = np.roll(result, time.size // 2 - int(np.argmax(o.power(result))))
        return o.product(result, np.conj(o.phasor(2 * np.pi * offset * time)))[:, None]

    return single


@c.replace("stretcher-options", (pulse_stretchers, "pulse_stretcher_addAnomalousDispersion_single"))
def _(original):
    def stretch(kind, distance, theta_in, wavelength0, time, field, spacing, *a):
        focal, options = (a[:1], a[1:]) if kind == "Martinez" else ((), a)
        verbose, m = (*options, *(False, -1)[len(options):])
        out = original(kind, distance, theta_in, wavelength0, time, field, spacing, *focal, False, m)
        if verbose:
            print("%s = %6.4f(cm)" % ("Grating to lens" if kind == "Martinez" else "Grating separation", optics.scalar(distance) * 100))
        return out

    return stretch


@c.replace("stretcher-gdd", (pulse_stretchers, "pulse_stretcher_addAnomalousDispersion_single"))
def _(original):
    def stretch(kind, distance, theta_in, wavelength0, time, field, spacing, *a):
        out = original(kind, distance, theta_in, wavelength0, time, field, spacing, *a)
        factor = -1
        if kind == "Martinez":  # l - f from each lens to the image: 2 (l - f) along the beam, times cos(theta)
            m = a[2] if len(a) > 2 else -1
            center = optics.centre_spectrum(*optics.pulse_columns(time, field), optics.scalar(wavelength0))[2]
            factor = -2 * math.sqrt(1 - (m * center * 1e-9 / optics.scalar(spacing) + math.sin(optics.scalar(theta_in))) ** 2)
        return (out[0], out[1] * factor, *out[2:])

    return stretch


# ------------------------------------------------------------------------ propagation
@c.replace("scaled-transform", (rmc_propagation, "_n2_prefactor"))
def _(original):
    def prefactor(fiber, sim, Omega):
        cs, model = (np.asarray(sim["cs"][name]).item() for name in ("cs", "model"))
        return original(fiber, sim, Omega) / (cs if model == 1 else 1)

    return prefactor


@c.replace("coupled-gain", (rmc_propagation, "stepping_MPA_MMGaussianGain_rmc"))
def _(original):
    def step(A0w, dt, sim, n2_prefactor, SK, SRa, SRb, D, rmc_D, haw, hbw, G, saturation):
        rmc, seen = rmc_propagation, {}
        kerr, product = rmc._nonlinear, rmc._product

        def nonlinear(At, *a):
            seen["At"] = At
            return kerr(At, *a)

        def with_gain(factor, term):
            out = product(factor, term)
            if "At" not in seen:
                return out  # the products of the linear operators
            At = seen.pop("At")
            return out + stepping._saturated_gain(At, stepping._ifft(At), dt, sim, SRa, G, saturation, At.shape[2])  # (time, plane, mode)

        with swap(rmc, _nonlinear=nonlinear, _product=with_gain):
            return rmc.stepping_MPA_nogain_rmc(A0w, dt, sim, n2_prefactor, SK, SRa, SRb, D, rmc_D, haw, hbw, G, saturation)

    return step


@c.replace("counter-pump", (rate_gain_propagation, "SteppingCaller_rategain"))
def _(original):
    def stepping_caller(*a):
        """The original asks for its planes before each sweep: the backward powers are mixed there."""
        rate, left, new, old, weight, looping = rate_gain_propagation, [], {}, {}, 1.0, False
        planes, floor = rate._initial_planes, float(np.ravel(a[1]["tol"])[0]) * float(np.ravel(a[1]["counterpump_power"])[0])

        def relaxed(direction, *b):
            nonlocal new, old, weight, looping
            out = planes(direction, *b)
            if direction != "forward":
                new = {name: out[name] for name in ("Power_pump_backward", "Power_ASE_backward")}  # filled in place by the sweep
                return out
            if looping:
                left.append(float(np.ravel(new["Power_pump_backward"][0])[0]))  # W, backward pump left at the seed input end
            looping = True
            if len(left) > 2:
                first, second = np.diff(left[-3:])
                if first * second < 0 and abs(second) > max(0.8 * abs(first), floor):  # it alternates without shrinking
                    weight = max(weight / 2, 1 / 8)
            if weight < 1:
                for name, values in new.items():
                    values[:] = [weight * x + (1 - weight) * y for x, y in zip(values, old[name])]
            old = {name: list(values) for name, values in new.items()}
            return out

        with swap(rate, _initial_planes=relaxed):
            return original(*a)

    return stepping_caller


# --------------------------------------------------------------------- fibre building
@c.replace("central-mode", (fibre_building, "solve_for_modes"))
def _(original):
    def solve(*, Nf=10, wavelength0=1060e-9, freq_range=50, **k):
        out = original(Nf=Nf, wavelength0=wavelength0, freq_range=freq_range, **k)
        if not np.any(np.round(np.asarray(out["wavelength"]) * 1e4) == round(wavelength0 * 1e10)):
            original(Nf=1, wavelength0=wavelength0, freq_range=0, **{**k, "num_modes": len(out["save_midx"]), "include_cladding_modes": True})
        return out

    return solve


@c.replace("central-file", (fibre_building, "delete_modeprofiles"))
def _(original):
    def delete(modes, folder, Nf, lambda0, freq_range, *, root="."):
        if Nf == 1 or freq_range == 0:
            return []
        grid = fibre_building._ascending_grid

        def others(*a):
            f, wavelength = grid(*a)
            return f, wavelength[np.round(wavelength * 1e4) != round(lambda0 * 1e10)]

        with swap(fibre_building, _ascending_grid=others):
            return original(modes, folder, Nf, lambda0, freq_range, root=root)

    return delete


# ----------------------------------------------------------------------- Judd-Ofelt
def _degeneracies(name):
    """2J+1 of the emitting and of the ground level in a name such as '4I13/2-4I15/2,'."""
    J = [float(a) / float(b or 1) for a, b in re.findall(r"\d+[A-Z](\d+)(?:/(\d+))?", name)]
    return 2 * J[0] + 1, 2 * J[1] + 1


@c.replace({"judd-ofelt", "fit-errors"}, (judd_ofelt_fit, "JOFA"))
def _(original):
    @np.errstate(all="ignore")
    def JOFA(NBS, bandsum_mode, BSB, BEL, bandsum, meanv, rare, host, *, data_folder,
             cross_section_file=None, output_folder="."):
        """The function of the port; the lines that change are marked."""

        NBS = int(NBS)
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
        TAGU = TAGS = 2 * NBS + 1
        if c.on("judd-ofelt"):
            TAGU, TAGS = np.transpose([_degeneracies(_text(data["layerM"].ravel()[row])) for row in rows])  # corrected: 2J+1 of the two levels

        squares = [_squared_index(slm, value) for value in meanv[:NBS]]
        if any(value < 0 for value in squares):
            raise NotImplementedError("an imaginary refractive index is not ported")
        N = np.sqrt(np.array(squares))
        NS = np.array([n * math.pow(3 / (math.pow(n, 2) + 2), 2) for n in N])
        NL = np.array([n * math.pow((math.pow(n, 2) + 2) / 3, 2) for n in N])
        SE = bandsum * 10.413487 * NS * TAGS / (meanv * 1000)
        omega = _inverse(np.dot(x.T, x)) @ np.dot(x.T, SE)
        ST = np.dot(x, omega)
        EA = 7.2166e-10 * NL * ST / (TAGU * real_power(meanv * 1000 * 0.0000001, 3))  # corrected: emitting level
        RL = 1000 * (1 / EA)
        errors = c.on("fit-errors")
        SSUM = total(real_power(SE - ST, 2), 0).item() / np.float64(NBS - 3 if errors else 2 * NBS - 2)  # corrected: 3 parameters, NBS bands
        RMS = np.sqrt(SSUM)
        SERR = np.sqrt(SSUM * np.diag(_inverse(np.dot(x.T, x)) if errors else x))  # corrected: variances of a least-squares fit
        if NBS == 1 and not errors:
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

    return JOFA
