"""Corrections of pyLaserPulse, applied over the faithful port ``compat.pylaserpulse``.  SI units, fields exp(i omega t - i beta z)."""

import numpy as np
from scipy import constants as const
from scipy.interpolate import interp1d

from . import Corrections
from ..compat.pylaserpulse import abstract_bases as ab, base_components as bc, exceptions as exc, pulse as pu, utils
from ..compat.pylaserpulse.catalogue_components import active_fibres as af, fibre_components as fc

corrections = c = Corrections("pyLaserPulse")
c.declare("erbium-cross-sections", "takes log(0) at the ends of the erbium table, so that every erbium fibre returns NaN")
c.declare("photon-noise-scale", "adds pi/(2 N^2) photon per mode instead of one, N being the number of points")
c.declare("ase-density", "adds spontaneous emission per hertz to spectra per rad/s: 2 pi too much")
c.declare("inversion-area", "divides by the mode area of each wave in the inversion, not by the doped area: 0.6 to 1.6 photon out per pump photon")
c.declare("doped-fibre-step", "applies dispersion and nonlinearity twice per step in a co-pumped doped fibre")
c.declare("raman-weight", "multiplies the delayed response by sqrt(2 pi)")
c.declare("erbium-lifetime", "gives erbium a lifetime of 1.5 ms instead of 10 ms")
c.declare("polarisation-coupling-phase", "turns the coherent coupling at half the rate, in the other direction, and holds it over each step")
c.declare("fibre-dispersion", "uses beta_2(omega) omega^2/2 for the whole curve instead of its double integral")
c.declare("grating-phase", "applies beta_2(omega) omega^2, twice the dispersion of the double pass")
c.declare("component-ase-loss", "applies the square of the transmission of a component to pump and spontaneous emission")
c.declare("signal-overlap", "sums the amplitude of the mode along a radius instead of its power over the disc of the core")
c.declare("gain-step", "takes a first-order step for the gain, of 5 mm or without limit")
c.declare("fibre-compressor-length", "searches negative lengths, then drops the sign")
c.declare("dispersion-list", "inserts two zeros in the list of the caller")
c.declare("measured-spectrum-chirp-sign", "gives beta_2 the sign opposite to the one of the fibres")
c.declare("supergaussian-duration", "keeps the constant of order 2 for every order")
c.declare("temporal-gain", "depletes the gain along the pulse at a rate that does not contain the gain")
c.declare("grating-angle", "keeps the diffraction angle of the central wavelength for the whole spectrum")
c.declare("incoherent-polarisation", "adds the amplitudes of the two polarisations of unpolarised light")
c.declare("grating-efficiency", "has pi/2 too much in the argument of the sinc")
c.declare("sech-duration", "rounds 2 arccosh(sqrt(2)) to 1.76")
c.declare("ase-share", "divides by the repetition rate in the share of the emission outside the time window")
c.declare("step-limit", "lets the step grow without limit when only weak waves change")

ERBIUM = (af.OFS_R37003, af.OFS_EDF07_PM, af.OFS_EDF08_PM, af.nLight_Er80_4_125_HD_PM, af.Thorlabs_Liekki_M5_980_125, af.Nufern_EDFC_980_HP)
MAX_PHASE = 0.05  # rad of nonlinear phase per step


def integrate_beta_2(beta_2, g):
    """Double integral over the angular frequency, zero value and zero slope at the centre (trapezoidal rule)."""
    for _ in range(2):
        beta_2 = np.concatenate(([0], np.cumsum(beta_2[1:] + beta_2[:-1]))) * g.dOmega / 2
        beta_2 = beta_2 - beta_2[g.midpoint]
    return beta_2


@c.replace("erbium-cross-sections", (utils, "load_cross_sections"))
def _(original):
    def load(filename, delimiter, axis, axis_scale, interp_kind="linear"):
        data = np.loadtxt(filename, delimiter=delimiter)
        data = data[np.argsort(data[:, 0])] * [axis_scale, 1, 1]
        out = []
        for column in (2, 1):
            y = interp1d(data[:, 0], data[:, column], kind=interp_kind, fill_value=0, bounds_error=False)(axis)
            y[y <= 0] = utils.arbsmall
            raw = data[data[:, column] > 0]  # corrected: rows at zero left out
            slope = np.gradient(np.log(raw[:, column]), raw[:, 0])
            seen, log = np.nonzero(y > utils.arbsmall)[0], np.log(y)
            left, right = seen[0], seen[-1]
            log[:left] = slope[-21:-1].mean() * (axis[:left] - axis[left]) + log[left]
            log[right:] = slope[:19].mean() * (axis[right:] - axis[right]) + log[right]
            y[axis > 0], y[axis < 0] = np.exp(log[axis > 0]), 0
            out.append(y)
        return *out, [data[:, 0].min(), data[:, 0].max()]

    return load


@c.replace("photon-noise-scale", (pu._pulse_base, "add_OPPM_noise"))
def _(original):
    def add(self, grid, topup=False, noise_seed=None):
        random = np.random.rand(self.field.size).reshape(self.field.shape) if noise_seed is None else noise_seed
        band = getattr(grid, "sim_idx", slice(None))
        one = np.zeros((2, grid.points), complex)
        one[:, band] = np.sqrt(const.hbar * grid.omega_window[band] / grid.dOmega)  # corrected: h nu per mode, J/(rad/s)
        one = utils.ifftshift(one * np.exp(-2j * np.pi * random), axes=-1) * grid.FFT_scale  # corrected: FFT_scale
        spec = utils.fft(self.field, axis=-1)
        if topup:  # corrected: only what is missing to reach one photon
            held = np.divide(abs(spec), abs(one), out=np.ones(spec.shape), where=abs(one) > 0)
            one = one * np.sqrt(np.maximum(1 - held**2, 0))
        spec += one
        self.field = utils.ifft(spec, axis=-1)

    return add


@c.replace("raman-weight", (utils, "load_Raman"))
def _(original):
    return lambda *a: original(*a) / np.sqrt(2 * np.pi)


@c.replace("erbium-lifetime", *((k, "__init__") for k in ERBIUM))
def _(original):
    def init(self, *a, **k):
        original(self, *a, **k)
        self.lifetime = 10e-3

    return init


@c.replace("polarisation-coupling-phase", (ab.fibre_base, "_DFWM_phasematching"))
def _(original):
    def phase(self, z):  # x is the slow axis: conj(A_x) A_y^2 turns as exp(2i (beta_x - beta_y) z)
        turn = 4j * np.pi * z / self.beat_length
        return np.array((np.exp(turn), np.exp(-turn)))

    return phase


@c.replace("polarisation-coupling-phase", (ab.fibre_base, "_RK4IP"))
def _(original):
    def step(self, phasematching, dz, field_spec):  # phasematching: at the start of the step
        half, turn = np.exp(-0.5 * self.linear_operator * dz), self._DFWM_phasematching(dz / 2)
        middle, end = phasematching * turn, phasematching * turn**2  # corrected: the phase follows the four stages
        slope = lambda spec, phase: self._nonlinear_step(utils.ifft(spec), dz, phase)
        start = half * field_spec
        k1 = half * slope(field_spec, phasematching)
        k2 = slope(start + k1 / 2, middle)
        k3 = slope(start + k2 / 2, middle)
        k4 = slope(half * (start + k3), end)
        return half * (start + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6

    return step


@c.replace("fibre-dispersion", (ab.fibre_base, "_make_linear_operator"))
def _(original):
    def make(self):
        self.linear_operator = 0.5 * self.loss + 1j * integrate_beta_2(self.beta_2, self.grid)
        self._linear_operator_definition()

    return make


@c.replace("grating-phase", (bc.grating_compressor, "make_phase"))
def _(original):
    def make(self):
        phase = utils.fftshift(np.exp(-1j * integrate_beta_2(self.beta_2, self.grid)))
        self.phase = phase[None, :].repeat(2, axis=0)

    return make


@c.replace("fibre-compressor-length", (bc.step_index_fibre_compressor, "apply_operators"))
def _(original):
    return lambda self, length, pulse: original(self, np.abs(length), pulse)


@c.replace("dispersion-list", (ab.fibre_base, "override_dispersion_using_Taylor_coefficients"))
def _(original):
    return lambda self, coefficients: original(self, list(coefficients))


@c.replace("dispersion-list", (ab.component_base, "make_dispersion"))
def _(original):
    def make(self):
        self.beta_list = None if self.beta_list is None else list(self.beta_list)
        original(self)

    return make


@c.replace("measured-spectrum-chirp-sign", (pu.pulse_from_measured_PSD, "make_pulse"))
def _(original):
    return lambda self, grid, file, threshold, beta_2, P_0: original(self, grid, file, threshold, -beta_2, P_0)


@c.replace({"supergaussian-duration", "sech-duration"}, (pu.pulse, "make_pulse"))
def _(original):
    def make(self, grid, pulse_shape, P_0, duration, order=2, chirp=0):
        t = grid.time_window / duration
        if pulse_shape == "Gauss" and order > 2 and order % 2 == 0 and c.on("supergaussian-duration"):
            base = np.exp(-0.5 * np.log(2) * (2 * t) ** order + 2j * np.log(2) * chirp * t**2)  # corrected
        elif pulse_shape == "sech" and c.on("sech-duration"):
            base = 1 / np.power(np.cosh(2 * np.arccosh(np.sqrt(2)) * t), 1 - 1j * chirp, dtype=complex)  # corrected
            base[np.isnan(base)] = 0
        else:
            return original(self, grid, pulse_shape, P_0, duration, order, chirp)
        self.field = (np.sqrt(P_0) * base[:, None].repeat(2, axis=1)).T  # P_0: one power for both axes, or one each

    return make


@c.replace("grating-angle", (bc.grating_compressor, "get_Taylors"))
def _(original):
    def get(self):  # beta_2 = -8 pi^2 c L / (omega^3 d^2 cos^3(angle)), double pass, L along the normal
        g, d = self.grid, self.groove_spacing
        w = g.omega_window_crop
        cos2 = 1 - (2 * np.pi * const.c / (w * d) - np.sin(self.input_angle)) ** 2
        ok = cos2 > 0
        self.beta_2 = np.zeros(g.points)
        self.beta_2[g.sim_idx[ok]] = -8 * np.pi**2 * const.c * self.grating_separation / (w[ok] ** 3 * d**2 * cos2[ok] ** 1.5)

    return get


@c.replace("grating-efficiency", (bc.grating_compressor, "get_diffraction_efficiency"))
def _(original):
    def get(self):  # Casini and Nelson, J. Opt. Soc. Am. A 31, 2179 (2014)
        s = self.grid.lambda_window / self.groove_spacing - np.sin(self.input_angle)
        s[np.abs(s) >= 1] = 1
        a, b = self.input_angle, self.blaze_angle
        rho = np.cos(a) / np.cos(a - b) if a >= b else np.cos(b)
        eff = np.sinc(rho * (np.cos(b) - np.sin(b) / np.tan((a + np.arcsin(s)) / 2))) ** 2  # corrected: no pi/2
        self.diff_efficiency = utils.ifftshift(np.nan_to_num(eff)[None, :].repeat(2, axis=0), axes=1)

    return get


@c.replace("step-limit", (ab.fibre_base, "_CQEM"))
def _(original):
    def control(self, photon_error, dz, distance, aux_spec, field_spec):
        dz, distance, spec = original(self, photon_error, dz, distance, aux_spec, field_spec)
        peak = np.max(np.sum(np.abs(utils.ifft(spec)) ** 2, axis=0))
        return min(dz, MAX_PHASE / (self.gamma * peak)) if peak > 0 else dz, distance, spec

    return control


def mean_inversion(fibre, spectrum, i, dz, rate):
    """Inversion at the start of the step or, with "gain-step", its mean over the step (Heun)."""
    s, find = fibre.stacks, fibre._get_inversion_two_level
    start = find(spectrum, s.inversion_abs_coeff[i], s.inversion_em_coeff[i], rate)
    if not c.on("gain-step"):
        return start
    g = s.directions[i] * fibre._get_gain_two_level(start, s.overlaps[i], s.em_cs[i], s.abs_cs[i])
    return (start + find(spectrum * np.exp(g * dz), s.inversion_abs_coeff[i], s.inversion_em_coeff[i], rate)) / 2


def over_step(g, dz):
    """Gain of a step and length over which its spontaneous emission counts: 1 + g dz, dz or exp(g dz), (exp(g dz) - 1)/g."""
    x, along = g * dz, np.full(np.shape(g), dz)
    if not c.on("gain-step"):
        return 1 + x, along
    np.divide(np.expm1(x), g, out=along, where=np.abs(x) > 1e-12)
    return np.exp(x), along


def one_photon_at_most(grid, field):
    """Noise that the input field holds: one photon per mode, less after a loss, J/(rad/s)."""
    return np.minimum(grid.energy_window_shift / grid.dOmega, np.abs(utils.fft(field, axis=-1) / grid.FFT_scale) ** 2)


def beyond_noise(ase, g, held):
    """The gain amplifies the noise ``held`` by the input: g held of the spontaneous emission is already there, only the rest is added."""
    return np.maximum(ase - g * held, 0) if c.on("photon-noise-scale") else ase


def second_half(dz):
    """Start of the second half step, for the phase of the polarisation coupling."""
    return dz / 2 if c.on("polarisation-coupling-phase") else 0


active = ab.active_fibre_base


@c.replace({"ase-density", "inversion-area"}, (active, "_stack_propagation_arrays_co_signal"), (active, "_stack_propagation_arrays_boundary_value_solver"))
def _(original):
    def stack(self, *a):
        s = original(self, *a)
        if c.on("ase-density"):
            s.ASE_coeff = s.ASE_coeff / (2 * np.pi)  # J/(rad/s) per metre
        if c.on("inversion-area"):
            for name, section in (("inversion_abs_coeff", s.abs_cs), ("inversion_em_coeff", s.em_cs)):
                setattr(s, name, section * s.dOmega * s.overlaps / (np.pi * self.core_diam**2 / 4 * s.energy_window))
        return s

    return stack


@c.replace("inversion-area", (active, "_precalculate_propagation_values"))
def _(original):
    def values(self):
        original(self)
        self.Esat = self.Esat * np.pi * self.core_diam**2 / 4 / (self.signal_mode_area_shift * self.signal_overlaps)

    return values


@c.replace("inversion-area", (af.NKT_DC_200_40_PZ_YB, "__init__"))
def _(original):
    def init(self, *a, **k):
        original(self, *a, **k)
        self._precalculate_propagation_values()  # the core is 40 um from here on, no longer 20 um

    return init


@c.replace("signal-overlap", (active, "get_overlaps_pump_core_light"))
def _(original):
    return lambda self, lambda_window, MFD: 1 - np.exp(-2 * (self.core_diam / MFD) ** 2)


@c.replace("signal-overlap", (active, "get_overlaps_signal_core_light"))
def _(original):
    def get(self, lambda_window_crop, MFD):
        i = self.grid.sim_idx
        return np.interp(np.arange(self.grid.points), i, 1 - np.exp(-2 * (self.core_diam / MFD[i]) ** 2))

    return get


@c.replace("gain-step", (active, "_Euler_frequency_domain_gain_field"))
def _(original):
    return staticmethod(lambda spec_field, dz, g, direction=1: spec_field * np.exp(0.5 * dz * direction * g))


@c.replace("temporal-gain", (active, "_Euler_approximate_mixed_domain_gain_field"))
def _(original):
    def gain(self, spec_field, dz, g, direction=1):
        spec_field = self._Euler_frequency_domain_gain_field(spec_field, dz, g, direction=direction)
        spec = np.sum(np.abs(spec_field) ** 2, axis=0)
        seen = spec >= 1e-6 * spec.max()
        g, energy = (np.average(x[seen], weights=spec[seen]) for x in (direction * g, self.Esat))
        f = utils.ifft(spec_field)
        past = np.cumsum(np.sum(np.abs(f) ** 2, axis=0)) * self.grid.dt / energy
        return utils.fft(f * np.exp(-g * -np.expm1(-past) * dz / 2))  # corrected: g and exp(-U/Esat)

    return gain


@c.replace("ase-share", (active, "__init__"))
def _(original):
    def init(self, g, ions, sections, rate, *a, **k):
        original(self, g, ions, sections, rate, *a, **k)
        for name in ("pump", "counter_pump", "co_core_ASE", "counter_core_ASE"):
            if hasattr(self, name):
                getattr(self, name).ASE_scaling = 1 - g.t_range * rate  # corrected: times the rate

    return init


@c.replace("component-ase-loss", (ab.component_base, "_propagate_spectrum"))
def _(original):
    def through(self, spectrum, omega):
        kept = self.transmission_spectrum
        self.transmission_spectrum = np.sqrt(kept)  # corrected: the port squares it
        try:
            return original(self, spectrum, omega)
        finally:
            self.transmission_spectrum = kept

    return through


@c.replace("incoherent-polarisation", (ab.component_base, "_propagate_spectrum"))
def _(original):  # corrected: the powers of the two polarisations add
    return lambda self, spectrum, omega: sum(original(self, spectrum * keep, omega) for keep in (np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])))


@c.replace("gain-step", (active, "_propagate_energy_spectra_boundary_value_solver"))
def _(original):  # copy of the port
    def propagate(self, indices, spectrum, repetition_rate, sample=False):
        dz = self.L / self.num_steps
        N2 = np.zeros(self.num_steps)
        if sample:
            num_points = indices.stop - indices.start
            samples = np.zeros((self.num_steps + 1, spectrum.shape[0], num_points))
            samples[0, :, :] = spectrum[:, indices]
        propagated = 0
        for i in range(self.num_steps):
            if propagated + dz > self.L:
                dz = self.L - propagated
            N2[i] = mean_inversion(self, spectrum[:, indices], indices, dz, repetition_rate)  # corrected: mean inversion over the step
            g = self._get_gain_two_level(N2[i], self.stacks.overlaps[indices], self.stacks.em_cs[indices], self.stacks.abs_cs[indices])
            ase = self._ASE_energy_term_Giles_model(self.stacks.ASE_coeff[indices], N2[i])
            gain, along = over_step(self.stacks.directions[indices] * g, dz)  # corrected: exponential
            spectrum = spectrum[:, indices] * gain + self.stacks.directions[indices] * ase * along
            propagated += dz
            if sample:
                samples[i + 1, :, :] = spectrum[:, indices]
        if sample:
            return (samples, N2)
        else:
            return (spectrum, N2)

    return propagate


@c.replace("gain-step", (active, "_get_propagation_samples_boundary_value_solver"))
def _(original):  # copy of the port
    def propagate(self, repetition_rate, spectrum, static_idx, update_idx, static_samples):
        dz = self.L / self.num_steps
        N2 = np.zeros(self.num_steps)
        samples = np.zeros((self.num_steps + 1, spectrum.shape[0], spectrum.shape[1]))
        samples[0, :, :] = spectrum
        propagated = 0
        for i in range(self.num_steps):
            spectrum[:, static_idx] = static_samples[i, :, static_idx]
            if propagated + dz > self.L:
                dz = self.L - propagated
            N2[i] = mean_inversion(self, spectrum, slice(None), dz, repetition_rate)  # corrected: mean inversion over the step
            g = self._get_gain_two_level(N2[i], self.stacks.overlaps[update_idx], self.stacks.em_cs[update_idx], self.stacks.abs_cs[update_idx])
            ase = self._ASE_energy_term_Giles_model(self.stacks.ASE_coeff[update_idx], N2[i])
            gain, along = over_step(self.stacks.directions[update_idx] * g, dz)  # corrected: exponential
            spectrum[:, update_idx] = spectrum[:, update_idx] * gain + self.stacks.directions[update_idx] * ase * along
            propagated += dz
            samples[i + 1, :, update_idx] = spectrum[:, update_idx]
        return (samples, N2)

    return propagate


@c.replace({"gain-step", "photon-noise-scale", "polarisation-coupling-phase"}, (active, "_propagate_boundary_value_solver_field"))
def _(original):  # copy of the port
    def propagate(self, field, repetition_rate, samples, spectrum, prev_N2, sampling=False, num_samples=np.inf):
        size = spectrum.shape[1]
        half_1 = slice(0, int(size / 2), 1)
        half_2 = slice(int(size / 2), size, 1)
        split_idx = (half_1, half_2)
        co_light = spectrum[:, half_1].copy()
        counter_light = spectrum[:, half_2].copy()
        i_sig = slice(0, self.grid.points, 1)
        i_pump = slice(self.grid.points, size, 1)
        dz = self.L / self.num_steps
        sample_interval = int(self.num_steps / num_samples)
        held = one_photon_at_most(self.grid, field)
        err = []
        if self.verbose:
            print("\nConvergence error (full field):")
        for j in range(self.num_iters):
            if j % 2 == 0:
                static = split_idx[0]
                update = split_idx[1]
            else:
                static = split_idx[1]
                update = split_idx[0]
            self.forward_propagation = not self.forward_propagation
            self.stacks.directions *= -1
            samples = samples[::-1, :, :]
            if self.forward_propagation:
                ufft = utils.fft(field, axis=-1)
            N2 = np.zeros(self.num_steps)
            propagated = 0
            if sampling and self.forward_propagation:
                take_samples = True
                field_samples = []
                dz_samples = []
                spectrum_samples = []
            for i in range(self.num_steps):
                if propagated + dz > self.L:
                    dz = self.L - propagated
                if self.forward_propagation:
                    phasematching = self._DFWM_phasematching(propagated)
                    ufft = self._RK4IP(phasematching, dz / 2.0, ufft)
                spectrum[:, static] = samples[i, :, static]
                N2[i] = mean_inversion(self, spectrum, slice(None), dz, repetition_rate)  # corrected: see mean_inversion
                g = self._get_gain_two_level(N2[i], self.stacks.overlaps[update], self.stacks.em_cs[update], self.stacks.abs_cs[update])
                ase = self._ASE_energy_term_Giles_model(self.stacks.ASE_coeff[update], N2[i])
                gain, along = over_step(self.stacks.directions[update] * g, dz)  # corrected: exponential
                if self.forward_propagation:
                    spec_update = spectrum[:, update]
                    dir_update = self.stacks.directions[update]
                    ufft = self._propagation_func(ufft, dz, g[i_sig], dir_update[i_sig])
                    ufft = self._add_ASE_field(ufft, beyond_noise(ase[i_sig], g[i_sig], held), along[i_sig], dir_update[i_sig])  # corrected
                    phasematching = self._DFWM_phasematching(propagated + second_half(dz))  # corrected
                    ufft = self._RK4IP(phasematching, dz / 2.0, ufft)
                    aux_pump = spec_update[:, i_pump] * gain[i_pump] + dir_update[i_pump] * ase[i_pump] * along[i_pump]  # corrected
                    aux_spec = (ufft.real ** 2 + ufft.imag ** 2) / self.grid.FFT_scale ** 2
                    spectrum[:, update] = np.hstack((aux_spec, aux_pump))
                    output_ufft = ufft
                    if sampling:
                        if take_samples and (i == 0 or i % sample_interval == 0):
                            dz_samples.append(dz * sample_interval)
                            field_samples.append(utils.ifft(ufft, axis=-1).copy())
                            spectrum_samples.append(spectrum.copy())
                else:
                    spectrum[:, update] = spectrum[:, update] * gain + self.stacks.directions[update] * ase * along  # corrected
                samples[i + 1, :, update] = spectrum[:, update]
                propagated += dz
            if j % 2 == 0:
                spectrum[:, static] = co_light
                samples[-1, :, static] = co_light
                counter_at_input = samples[-1, :, update]
            else:
                spectrum[:, static] = counter_light
                samples[-1, :, static] = counter_light
                co_at_output = samples[-1, :, update]
                err.append(np.sum(np.abs(prev_N2 - N2) / N2))
                if self.verbose:
                    print("\t", err[-1])
                if len(err) > 5:
                    diff_err = np.diff(err)
                    mean_diff_err = np.mean(diff_err)
                if err[-1] < self.convergence_tol:
                    break
                if j >= 50 and mean_diff_err >= 0:
                    msg = "\n\nThe propagation method isn't converging after %d iterations.\nPlease revise the pump, fibre, or signal parameters." % j
                    raise exc.PropagationMethodNotConvergingError(msg)
                else:
                    prev_N2 = N2
                    if sampling and min(err) <= 10 * self.convergence_tol:
                        take_samples = True
                    elif sampling and min(err) >= 10 * self.convergence_tol:
                        take_samples = False
            if self.forward_propagation and np.any(np.isnan(ufft)):
                msg = "Propagation results in NaN field elements. Please decrease the propagation tolerance or change the amplifier parameters."
                raise exc.NanFieldError(msg)
        if sampling:
            dz_samples.append(dz * sample_interval)
            field_samples.append(utils.ifft(ufft, axis=-1).copy())
            spectrum_samples.append(spectrum.copy())
            return (np.append(co_at_output, counter_at_input, axis=1), utils.ifft(output_ufft, axis=-1), samples, N2, err, dz_samples, field_samples, np.asarray(spectrum_samples))
        else:
            return (np.append(co_at_output, counter_at_input, axis=1), utils.ifft(output_ufft, axis=-1), samples, N2, err)

    return propagate


@c.replace({"doped-fibre-step", "gain-step", "photon-noise-scale", "polarisation-coupling-phase"}, (active, "_propagate_co_signal_field"))
def _(original):  # copy of the port
    def propagate(self, field, repetition_rate, dz, sampling=False, sample_interval=0.01):
        propagated_distance = 0
        held = one_photon_at_most(self.grid, field)
        size = self.stacks.spectra.shape[1]
        share = 0.5 if c.on("doped-fibre-step") else 1
        ufft = utils.fft(field, axis=-1)
        i_sig = slice(0, self.grid.points, 1)
        i_pump = slice(self.grid.points, size, 1)
        if sampling:
            sample_count = 1
            field_samples = []
            dz_samples = []
            if self.L <= sample_interval:
                sample_interval = self.L / 2.0
            sample = False
        while propagated_distance < self.L:
            dz_updated = dz
            if propagated_distance + dz > self.L:
                dz = self.L - propagated_distance
            if sampling:
                if propagated_distance > sample_count * sample_interval:
                    dz = propagated_distance % sample_interval
                    sample = True
            phasematching = self._DFWM_phasematching(propagated_distance)
            start_photon_number = self._CQEM_photon_count_with_loss(ufft, dz / 2.0)
            aux_ufft = self._RK4IP(phasematching, dz * share, ufft)  # corrected: dz / 2
            finish_photon_number = self._CQEM_photon_count(aux_ufft)
            ufft = aux_ufft
            error = abs(start_photon_number - finish_photon_number) / start_photon_number
            aux_dz_1 = self._CQEM_adjust_dz_only(error, dz)
            N2 = mean_inversion(self, self.stacks.spectra, slice(None), dz, repetition_rate)  # corrected: see mean_inversion
            g = self._get_gain_two_level(N2, self.stacks.overlaps, self.stacks.em_cs, self.stacks.abs_cs)
            ase = self._ASE_energy_term_Giles_model(self.stacks.ASE_coeff, N2)
            ufft = self._propagation_func(ufft, dz, g[i_sig])
            gain, along = over_step(g, dz)  # corrected: exponential
            ufft = self._add_ASE_field(ufft, beyond_noise(ase[i_sig], g[i_sig], held), along[i_sig])  # corrected
            aux_pump = self.stacks.spectra[:, i_pump] * gain[i_pump] + ase[i_pump] * along[i_pump]  # corrected
            aux_spec = (ufft.real ** 2 + ufft.imag ** 2) / self.grid.FFT_scale ** 2
            self.stacks.spectra = np.hstack((aux_spec, aux_pump))
            phasematching = self._DFWM_phasematching(propagated_distance + second_half(dz))  # corrected
            start_photon_number = self._CQEM_photon_count_with_loss(ufft, dz / 2.0)
            aux_ufft = self._RK4IP(phasematching, dz * share, ufft)  # corrected: dz / 2
            finish_photon_number = self._CQEM_photon_count(aux_ufft)
            ufft = aux_ufft
            error = abs(start_photon_number - finish_photon_number) / start_photon_number
            aux_dz_2 = self._CQEM_adjust_dz_only(error, dz)
            if sampling:
                if sample:
                    dz_samples.append(sample_interval)
                    field_samples.append(utils.ifft(ufft, axis=-1))
                    sample_count += 1
                    sample = False
            propagated_distance += dz
            dz = (aux_dz_1 + aux_dz_2) / 2.0
            if c.on("gain-step"):
                dz = min(dz, 5e-3)  # corrected: at most the step of the boundary value solver
            if np.any(np.isnan(ufft)):
                if sampling:
                    return (np.ones_like(ufft) * np.nan, dz_updated, field_samples, dz_samples)
                else:
                    return (np.ones_like(ufft) * np.nan, dz_updated)
        if sampling:
            dz_samples.append(sample_interval)
            field_samples.append(utils.ifft(ufft, axis=-1))
            return (utils.ifft(ufft, axis=-1), dz_updated, field_samples, dz_samples)
        else:
            return (utils.ifft(ufft, axis=-1), dz_updated)

    return propagate


LITERAL = (fc.AFR_fast_axis_blocking_isolator_PMI_03_1_P_N_B_F, fc.DKPhotonics_P_WDM_iso_tap_980_1550,  # three more have a measured table instead
           fc.Opneti_1x2_PM_filter_coupler_500mW, fc.Opneti_PM_isolator_WDM_hybrid)


def with_loss(component, *args, loss_dB=None, **options):
    """Catalogue component whose insertion loss is given in dB; ``None`` keeps the number of the catalogue (a fraction)."""
    if component not in LITERAL:
        raise ValueError("only for the components whose loss is written as a plain number")
    made = component(*args, **options)
    if loss_dB is not None:
        made.component.loss = 1 - 10 ** (-loss_dB / 10)
        made.component.make_transmission_spectrum()
    return made
