"""Faithful isolated GPL-3.0-or-later pyLaserPulse base components."""

from __future__ import annotations

import numpy as np
import scipy.constants as const
import scipy.optimize as opt
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from . import abstract_bases as bases
from . import utils


class step_index_passive_fibre(bases.fibre_base):
    """Base class for passive step-index fibres."""

    def __init__(
        self,
        g,
        length,
        loss_file,
        Raman_file,
        core_diam,
        NA,
        beat_length,
        n2,
        fR,
        tol,
        Sellmeier_file,
        verbose=False,
    ):
        super().__init__(
            g,
            length,
            loss_file,
            Raman_file,
            beat_length,
            n2,
            fR,
            tol,
            verbose=verbose,
        )
        self.core_diam = core_diam
        self.NA = NA
        self.cladding_ref_index = np.zeros((g.points))
        self.cladding_ref_index[g.sim_idx] = utils.Sellmeier(
            self.grid.lambda_window_crop, Sellmeier_file
        )
        self.signal_ref_index = np.zeros((g.points))
        self.signal_ref_index[g.sim_idx] = (
            NA**2 + self.cladding_ref_index[g.sim_idx] ** 2
        ) ** 0.5
        self.delta_n = (
            self.signal_ref_index[g.midpoint]
            - self.cladding_ref_index[g.midpoint]
        )
        self.get_propagation_parameters()
        self.get_GNLSE_and_birefringence_parameters()

    def get_propagation_parameters(self):
        self.beta_2 = np.zeros((self.grid.points))
        k = 2 * np.pi / self.grid.lambda_window_crop
        self.NA = np.sqrt(
            self.signal_ref_index[self.grid.sim_idx] ** 2
            - self.cladding_ref_index[self.grid.sim_idx] ** 2
        )
        self.V = k * self.core_diam * self.NA / 2

        delta = (
            self.signal_ref_index[self.grid.sim_idx]
            - self.cladding_ref_index[self.grid.sim_idx]
        ) / self.cladding_ref_index[self.grid.sim_idx]
        u = (1 + np.sqrt(2)) * self.V / (1 + (4 + self.V**4) ** 0.25)
        beta = k * (1 + delta - delta * (u**2 / self.V**2))
        b = (
            beta
            / (k / self.cladding_ref_index[self.grid.sim_idx])
            - self.cladding_ref_index[self.grid.sim_idx]
        ) / self.delta_n

        decimate = 1
        k_vac = k / self.signal_ref_index[self.grid.sim_idx]
        if self.grid.points > 1024:
            step = int(np.floor(self.grid.crop_points / 1024))
            if step > 1:
                decimate = step

        part_1 = np.gradient(
            k[::decimate], k_vac[::decimate], edge_order=2
        )
        part_2 = np.gradient(
            self.V[::decimate] * b[::decimate],
            self.V[::decimate],
            edge_order=2,
        )
        part_2 *= (
            self.cladding_ref_index[self.grid.sim_idx][::decimate]
            * delta[::decimate]
        )

        beta_1 = (part_1 + part_2) / const.c
        beta_2 = np.gradient(
            beta_1,
            self.grid.omega_window_crop[::decimate],
            edge_order=2,
        )

        if decimate > 1:
            beta_2 = savgol_filter(beta_2, 4, 1)
            f = interp1d(
                self.grid.lambda_window_crop[::decimate],
                beta_2,
                kind="linear",
                fill_value="extrapolate",
            )
            self.beta_2[self.grid.sim_idx] = f(
                self.grid.lambda_window_crop
            )
        else:
            self.beta_2[self.grid.sim_idx] = beta_2

        self.D = (
            -2
            * np.pi
            * const.c
            * self.beta_2[self.grid.sim_idx]
            / self.grid.lambda_window_crop**2
        )


class photonic_crystal_passive_fibre(bases.fibre_base):
    """Base class for passive hexagonal-lattice photonic-crystal fibres."""

    def __init__(
        self,
        g,
        length,
        loss_file,
        Raman_file,
        hole_pitch,
        hole_diam_over_pitch,
        beat_length,
        n2,
        fR,
        tol,
        Sellmeier_file,
        core_diam=None,
        verbose=False,
    ):
        super().__init__(
            g,
            length,
            loss_file,
            Raman_file,
            beat_length,
            n2,
            fR,
            tol,
            verbose=verbose,
        )
        self.hole_diam = hole_diam_over_pitch
        self.hole_pitch = hole_pitch
        if core_diam is not None:
            self.core_diam = core_diam
        else:
            self.core_diam = 2 * self.hole_pitch / np.sqrt(3)
        self.core_radius = self.core_diam / 2
        self.Sellmeier_file = Sellmeier_file
        self.material_ref_index = np.zeros((g.points))
        self.material_ref_index[g.sim_idx] = utils.Sellmeier(
            g.lambda_window_crop, self.Sellmeier_file
        )

        self.a = np.array(
            (
                (0.54808, 0.71041, 0.16904, -1.52736),
                (5.00401, 9.73491, 1.85765, 1.06745),
                (-10.43248, 47.41496, 18.96849, 1.93229),
                (8.22992, -437.50962, -42.4318, 3.89),
            )
        )
        self.b = np.array(
            (
                (5, 1.8, 1.7, -0.84),
                (7, 7.32, 10, 1.02),
                (9, 22.8, 14, 13.4),
            )
        )
        self.c = np.array(
            (
                (-0.0973, 0.53193, 0.24876, 5.29801),
                (-16.70566, 6.70858, 2.72423, 0.05142),
                (67.13845, 52.04855, 13.28649, -5.18302),
                (-50.25518, -540.66947, -36.80372, 2.7641),
            )
        )
        self.d = np.array(
            (
                (7, 1.49, 3.85, -2),
                (9, 6.58, 10, 0.41),
                (10, 24.8, 15, 6),
            )
        )

        self.get_propagation_parameters(
            g.lambda_window_crop, g.sim_idx_midpoint, g.omega_window_crop
        )
        self.get_GNLSE_and_birefringence_parameters()

    def get_propagation_parameters(
        self, lambda_window_crop, sim_idx_midpoint, omega_window
    ):
        self.signal_ref_index = np.zeros((self.grid.points))
        self.beta_2 = np.zeros((self.grid.points))
        (
            self.V,
            self.signal_ref_index[self.grid.sim_idx],
            self.D,
            self.beta_2[self.grid.sim_idx],
        ) = utils.PCF_propagation_parameters_K_Saitoh(
            lambda_window_crop,
            sim_idx_midpoint,
            omega_window,
            self.a,
            self.b,
            self.c,
            self.d,
            self.hole_pitch,
            self.hole_diam,
            self.core_radius,
            self.Sellmeier_file,
        )


class step_index_active_fibre(
    bases.active_fibre_base, step_index_passive_fibre
):
    """Active step-index fibre."""

    def __init__(
        self,
        g,
        length,
        loss_file,
        Raman_file,
        core_diam,
        NA,
        beat_length,
        n2,
        fR,
        tol,
        doping_concentration,
        cross_section_file,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        Sellmeier_file,
        boundary_conditions,
        lifetime=1.5e-3,
        cladding_pumping={},
        time_domain_gain=False,
        verbose=False,
    ):
        step_index_passive_fibre.__init__(
            self,
            g,
            length,
            loss_file,
            Raman_file,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            Sellmeier_file,
            verbose=verbose,
        )

        self.cladding_pumping = cladding_pumping
        if self.cladding_pumping:
            key_list = [
                "pump_core_diam",
                "pump_delta_n",
                "pump_cladding_n",
            ]
            utils.check_dict_keys(
                key_list, cladding_pumping, "cladding_pumping"
            )
            self.pump_core_diam = self.cladding_pumping["pump_core_diam"]
            self.pump_delta_n = self.cladding_pumping["pump_delta_n"]
            self.pump_cladding_ref_index = self.cladding_pumping[
                "pump_cladding_n"
            ]
        else:
            self.pump_core_diam = self.core_diam
            self.pump_delta_n = self.delta_n

        bases.active_fibre_base.__init__(
            self,
            g,
            doping_concentration,
            cross_section_file,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            Sellmeier_file,
            lifetime,
            cladding_pumping,
            time_domain_gain,
            boundary_conditions,
            verbose=verbose,
        )

        if self.cladding_pumping:
            (
                self.core_ASE_effective_MFD,
                self.core_ASE_mode_area,
            ) = self.get_pump_and_ASE_propagation_parameters(
                self.Petermann_II,
                self.co_core_ASE.lambda_window,
                self.core_ASE_ref_index,
                self.core_ASE_cladding_ref_index,
                self.core_diam,
            )
            self.core_ASE_overlaps = self.get_overlaps_pump_core_light(
                self.co_core_ASE.lambda_window,
                self.core_ASE_effective_MFD,
            )

    @staticmethod
    def get_pump_and_ASE_propagation_parameters(
        P_II, lambda_window, core_index, cladding_index, core_diam
    ):
        k = 2 * np.pi / lambda_window
        NA = np.sqrt(core_index**2 - cladding_index**2)
        V = k * core_diam * NA / 2
        p_II = P_II(V)
        effective_MFD = core_diam * p_II
        mode_area = np.pi * (effective_MFD / 2) ** 2
        return effective_MFD, mode_area

    def get_pump_refractive_index(self):
        if self.cladding_pumping:
            self.pump_ref_index = (
                self.pump_cladding_ref_index + self.pump_delta_n
            )
        else:
            self.pump_cladding_ref_index = utils.Sellmeier(
                self.pump.lambda_window, self.Sellmeier_file
            )
            self.pump_ref_index = (
                self.pump_cladding_ref_index + self.pump_delta_n
            )
            (
                self.pump_effective_MFD,
                self.pump_mode_area,
            ) = self.get_pump_and_ASE_propagation_parameters(
                self.Petermann_II,
                self.pump.lambda_window,
                self.pump_ref_index,
                self.pump_cladding_ref_index,
                self.pump_core_diam,
            )


class photonic_crystal_active_fibre(
    bases.active_fibre_base, photonic_crystal_passive_fibre
):
    """Active hexagonal-lattice photonic-crystal fibre."""

    def __init__(
        self,
        g,
        length,
        loss_file,
        Raman_file,
        hole_pitch,
        hole_diam_over_pitch,
        beat_length,
        n2,
        fR,
        tol,
        doping_concentration,
        cross_section_file,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        Sellmeier_file,
        boundary_conditions,
        core_diam=None,
        lifetime=1.5e-3,
        cladding_pumping={},
        time_domain_gain=False,
        verbose=False,
    ):
        photonic_crystal_passive_fibre.__init__(
            self,
            g,
            length,
            loss_file,
            Raman_file,
            hole_pitch,
            hole_diam_over_pitch,
            beat_length,
            n2,
            fR,
            tol,
            Sellmeier_file,
            core_diam=core_diam,
            verbose=verbose,
        )

        self.cladding_pumping = cladding_pumping
        if self.cladding_pumping:
            key_list = [
                "pump_core_diam",
                "pump_delta_n",
                "pump_cladding_n",
            ]
            utils.check_dict_keys(
                key_list, cladding_pumping, "cladding_pumping"
            )
            self.pump_core_diam = self.cladding_pumping["pump_core_diam"]
            self.pump_delta_n = self.cladding_pumping["pump_delta_n"]
            self.pump_cladding_ref_index = self.cladding_pumping[
                "pump_cladding_n"
            ]
        else:
            self.pump_core_diam = self.core_diam

        bases.active_fibre_base.__init__(
            self,
            g,
            doping_concentration,
            cross_section_file,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            Sellmeier_file,
            lifetime,
            cladding_pumping,
            time_domain_gain,
            boundary_conditions,
            verbose=verbose,
        )

        if self.cladding_pumping:
            p_II = self.Petermann_II(self.core_ASE_V)
            (
                self.core_ASE_effective_MFD,
                self.core_ASE_mode_area,
            ) = self.get_pump_and_ASE_propagation_parameters(
                p_II, self.core_diam
            )
            self.core_ASE_overlaps = self.get_overlaps_pump_core_light(
                self.co_core_ASE.lambda_window,
                self.core_ASE_effective_MFD,
            )

    @staticmethod
    def get_pump_and_ASE_propagation_parameters(p_II, core_diam):
        effective_MFD = core_diam * p_II
        mode_area = np.pi * (effective_MFD / 2) ** 2
        return effective_MFD, mode_area

    def get_pump_refractive_index(self):
        if self.cladding_pumping:
            self.pump_ref_index = (
                self.pump_cladding_ref_index + self.pump_delta_n
            )
        else:
            (
                V,
                self.pump_ref_index,
                _,
                _,
            ) = utils.PCF_propagation_parameters_K_Saitoh(
                self.pump.lambda_window,
                self.pump.midpoint,
                self.pump.omega_window,
                self.a,
                self.b,
                self.c,
                self.d,
                self.hole_pitch,
                self.hole_diam,
                self.core_radius,
                self.Sellmeier_file,
            )
            p_II = self.Petermann_II(V)
            (
                self.pump_effective_MFD,
                self.pump_mode_area,
            ) = self.get_pump_and_ASE_propagation_parameters(
                p_II, self.core_diam
            )


class component(bases.component_base):
    """Generic optical component using the historical base propagators."""

    def __init__(
        self,
        loss,
        transmission_bandwidth,
        lambda_c,
        epsilon,
        theta,
        beamsplitting,
        g,
        crosstalk,
        order=2,
        output_coupler=False,
        coupler_type="polarization",
        beta_list=None,
        gdm=0,
    ):
        super().__init__(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            theta,
            beamsplitting,
            g,
            crosstalk,
            order=order,
            output_coupler=output_coupler,
            coupler_type=coupler_type,
            beta_list=beta_list,
            gdm=gdm,
        )

    @bases.component_base.propagator
    def propagate(self, pulse):
        return pulse

    @bases.component_base.ESD_propagator
    def propagate_spectrum(self, spectrum, omega_axis):
        return spectrum


class fibre_component:
    """A component placed between input and output fibres."""

    def __init__(
        self,
        g,
        input_fibre,
        output_fibre,
        loss,
        transmission_bandwidth,
        lambda_c,
        epsilon,
        theta,
        beamsplitting,
        crosstalk,
        order=2,
        output_coupler=False,
        coupler_type="beamsplitter",
        beta_list=None,
        component_gdm=0,
        verbose=False,
    ):
        self.input_fibre = input_fibre
        self.output_fibre = output_fibre
        self.component = component(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            theta,
            beamsplitting,
            g,
            crosstalk,
            order=order,
            output_coupler=output_coupler,
            coupler_type=coupler_type,
            beta_list=beta_list,
            gdm=component_gdm,
        )
        if verbose:
            self.make_verbose()

    def make_verbose(self):
        self.input_fibre.make_verbose()
        self.component.make_verbose()
        self.output_fibre.make_verbose()

    def make_silent(self):
        self.input_fibre.make_silent()
        self.component.make_silent()
        self.output_fibre.make_silent()

    def propagate(self, pulse):
        pulse = self.input_fibre.propagate(pulse)
        pulse = self.component.propagate(pulse)
        pulse = self.output_fibre.propagate(pulse)
        return pulse

    def propagate_spectrum(self, spectrum, omega_axis):
        spectrum = self.component.propagate_spectrum(spectrum, omega_axis)
        return spectrum


class pulse_picker(bases.component_base):
    """AOM, EOM, or low-repetition-rate chopper model."""

    def __init__(
        self,
        loss,
        transmission_bandwidth,
        lambda_c,
        epsilon,
        theta,
        beamsplitting,
        g,
        crosstalk,
        time_open,
        rate_reduction_factor,
        input_rep_rate,
        order=2,
        output_coupler=False,
        coupler_type="polarization",
        beta_list=None,
        gdm=0,
    ):
        super().__init__(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            theta,
            beamsplitting,
            g,
            crosstalk,
            order,
            output_coupler,
            coupler_type,
            beta_list,
            gdm,
        )
        self.time_open = time_open
        if not isinstance(rate_reduction_factor, int):
            raise ValueError(
                "pulse_picker.rate_reduction_factor must be an integer"
            )
        self.rate_reduction_factor = rate_reduction_factor
        self.input_rep_rate = input_rep_rate
        self.output_rep_rate = input_rep_rate / self.rate_reduction_factor
        self.duty_cycle = self.time_open * self.output_rep_rate
        self.make_temporal_transmission_window()

    def make_temporal_transmission_window(self):
        sigma = self.time_open / 2
        argument = self.grid.time_window**2 / sigma**2
        argument = argument**10
        self.temporal_transmission_window = np.exp(-1 * argument)[
            None, :
        ].repeat(2, axis=0)

    def apply_temporal_transmission_window(self, field):
        field *= np.sqrt(self.temporal_transmission_window)
        return field

    @bases.component_base.propagator
    def propagate(self, pulse):
        pulse.repetition_rate = (
            pulse.repetition_rate / self.rate_reduction_factor
        )
        pulse.field = self.apply_temporal_transmission_window(pulse.field)
        return pulse

    @bases.component_base.ESD_propagator
    def propagate_spectrum(self, spectrum, omega_axis):
        spectrum *= self.duty_cycle
        return spectrum


class fibre_pulse_picker:
    """A pulse picker placed between input and output fibres."""

    def __init__(
        self,
        g,
        input_fibre,
        output_fibre,
        loss,
        transmission_bandwidth,
        lambda_c,
        epsilon,
        theta,
        beamsplitting,
        crosstalk,
        time_open,
        rate_reduction_factor,
        input_rep_rate,
        order=2,
        output_coupler=False,
        coupler_type="polarization",
        beta_list=None,
        gdm=0,
        verbose=False,
    ):
        self.input_fibre = input_fibre
        self.output_fibre = output_fibre
        self.pulse_picker = pulse_picker(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            theta,
            beamsplitting,
            g,
            crosstalk,
            time_open,
            rate_reduction_factor,
            input_rep_rate,
            order=order,
            output_coupler=output_coupler,
            coupler_type=coupler_type,
            beta_list=beta_list,
            gdm=gdm,
        )
        if verbose:
            self.make_verbose()

    def make_verbose(self):
        self.input_fibre.make_verbose()
        self.pulse_picker.make_verbose()
        self.output_fibre.make_verbose()

    def make_silent(self):
        self.input_fibre.make_silent()
        self.component.make_silent()
        self.output_fibre.make_silent()

    def propagate(self, pulse):
        pulse = self.input_fibre.propagate(pulse)
        pulse = self.pulse_picker.propagate(pulse)
        pulse = self.output_fibre.propagate(pulse)
        return pulse

    def propagate_spectrum(self, spectrum, omega_axis):
        spectrum = self.pulse_picker.propagate_spectrum(spectrum, omega_axis)
        return spectrum


class grating_compressor(component):
    """Diffraction-grating compressor core."""

    def __init__(
        self,
        loss,
        transmission_bandwidth,
        coating_material_path,
        lambda_c,
        epsilon,
        theta,
        beamsplitting,
        crosstalk,
        grating_separation,
        input_angle,
        groove_density,
        g,
        order=2,
        optimize=False,
        verbose=False,
        output_coupler=False,
        coupler_type="polarization",
    ):
        super().__init__(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            theta,
            beamsplitting,
            g,
            crosstalk,
            order,
            output_coupler,
            coupler_type,
        )
        self.grating_separation = np.abs(grating_separation)
        self.input_angle = input_angle
        self.groove_density = groove_density * 1000
        self.groove_spacing = 1 / self.groove_density
        self.lambda_blaze = self.grid.lambda_c
        self.blaze_angle = np.arcsin(
            self.lambda_blaze / (2 * self.groove_spacing)
        )
        self.get_diffraction_angle()
        self.get_diffraction_efficiency()
        self.coating_filename = coating_material_path
        self.reflectivity = utils.interpolate_data_from_file(
            self.coating_filename,
            self.grid.lambda_window,
            1e-9,
            1,
            "quadratic",
            False,
        )
        self.reflectivity = self.reflectivity[None, :].repeat(2, axis=0)
        self.reflectivity = utils.ifftshift(self.reflectivity, axes=-1)
        self.run_optimization = optimize
        self.verbose = verbose
        self.get_Taylors()

    def get_diffraction_angle(self):
        self.diff_angle = np.arcsin(
            (1 * self.lambda_blaze / self.groove_spacing)
            - np.sin(self.input_angle)
        )

    def get_diffraction_efficiency(self):
        arg = (self.grid.lambda_window / self.groove_spacing) - np.sin(
            self.input_angle
        )
        arg[np.abs(arg) >= 1] = 1
        diff_angles = np.arcsin(arg)

        rho = None
        if self.input_angle >= self.blaze_angle:
            rho = np.cos(self.input_angle) / np.cos(
                self.input_angle - self.blaze_angle
            )
        else:
            rho = np.cos(self.blaze_angle)

        term1 = 0.5 * np.pi * rho
        term2 = np.cos(self.blaze_angle)
        term3 = np.sin(self.blaze_angle) / np.tan(
            (self.input_angle + diff_angles) / 2
        )
        self.diff_efficiency = np.sinc(term1 * (term2 - term3)) ** 2
        self.diff_efficiency[np.isnan(self.diff_efficiency)] = 0
        self.diff_efficiency = self.diff_efficiency[None, :].repeat(
            2, axis=0
        )
        self.diff_efficiency = utils.ifftshift(
            self.diff_efficiency, axes=1
        )

    def apply_transmission_spectrum(self, field, photon_spec):
        spectrum = utils.fft(field)
        self.transmission_spectrum = (
            self.transmission_spectrum
            * self.diff_efficiency
            * self.reflectivity
        )
        self.transmission_spectrum = self.transmission_spectrum**4
        trans_window = self._include_partition_noise(photon_spec)
        spectrum *= np.sqrt(trans_window)
        field = utils.ifft(spectrum)
        self.make_transmission_spectrum()
        return field

    def get_Taylors(self):
        self.beta_2 = np.zeros((self.grid.points))
        factor_1 = (
            -8
            * np.pi**2
            * const.c
            / (
                self.grid.omega_window_crop**3
                * self.groove_spacing**2
            )
        )
        factor_2 = self.grating_separation / np.cos(self.diff_angle)
        factor_3 = 1
        factor_4 = 2 * np.pi * const.c
        factor_5 = self.grid.omega_window_crop * self.groove_spacing
        factor_6 = np.sin(self.input_angle)
        self.beta_2[self.grid.sim_idx] = (
            factor_1
            * factor_2
            / (factor_3 - ((factor_4 / factor_5) - factor_6) ** 2)
        )

    def make_phase(self):
        self.phase = utils.fftshift(
            np.exp(-1j * self.beta_2 * self.grid.omega**2)
        )
        self.phase = self.phase[None, :].repeat(2, axis=0)

    def propagate(self, pulse):
        self.make_transmission_spectrum()
        self.make_Jones_matrix()
        input_field = pulse.field.copy()
        abs_spec = np.abs(utils.fft(input_field, axis=-1))
        transform_limit = utils.ifftshift(
            utils.ifft(abs_spec, axis=-1), axes=-1
        )
        transform_limit = np.sum(np.abs(transform_limit) ** 2, axis=0)
        if self.run_optimization:
            if self.verbose:
                print("\nOptimizing\n\n")

            def func(params):
                return np.abs(
                    (
                        np.amax(transform_limit)
                        - np.amax(
                            np.sum(
                                np.abs(self.optimize(params, pulse)) ** 2,
                                axis=0,
                            )
                        )
                    )
                ) / np.amax(transform_limit)

            compressor_parameters = [
                self.grating_separation,
                self.input_angle,
            ]
            options = {
                "maxiter": 100,
                "adaptive": True,
                "fatol": 0.001,
                "xatol": 0.001,
            }
            kword = {"method": "Nelder-Mead", "options": options}
            self.optimization_output = opt.basinhopping(
                func,
                compressor_parameters,
                niter=10,
                T=100,
                stepsize=0.5e-3,
                minimizer_kwargs=kword,
            )
            self.grating_separation = np.abs(
                self.optimization_output.x[0]
            )
            self.input_angle = self.optimization_output.x[1]

            pulse.field = self.apply_operators(pulse)
            if self.verbose:
                self.print_optimization_information()
        else:
            pulse.field = self.apply_operators(pulse)

        if self.verbose:
            self.print_compressor_and_pulse_information(
                input_field, pulse.field, transform_limit
            )
        if pulse.high_res_samples:
            pulse.high_res_field_samples.append(pulse.field)
            pulse.high_res_rep_rate_samples.append(pulse.repetition_rate)
            if len(pulse.high_res_B_integral_samples) > 0:
                pulse.high_res_B_integral_samples.append(
                    pulse.high_res_B_integral_samples[-1]
                )
            else:
                pulse.high_res_B_integral_samples.append(0)
            pulse.high_res_field_sample_points.append(
                pulse.high_res_sample_interval
            )
        return pulse

    def apply_operators(self, pulse):
        pulse_field = pulse.field.copy()
        pulse.get_photon_spectrum(self.grid, pulse_field)
        photon_spec = pulse.photon_spectrum.copy()
        self.get_Taylors()
        self.make_phase()
        pulse_field = self.apply_transmission_spectrum(
            pulse_field, photon_spec
        )
        pulse_field = self.apply_Jones_matrix(pulse_field)
        pulse_field = utils.ifft(utils.fft(pulse_field) * self.phase)
        return pulse_field

    def optimize(self, compressor_parameters, pulse):
        self.grating_separation = np.abs(compressor_parameters[0])
        self.input_angle = compressor_parameters[1]
        self.get_diffraction_angle()
        self.get_diffraction_efficiency()
        pulse_field = self.apply_operators(pulse)
        return pulse_field

    def print_optimization_information(self):
        print(
            "Convergence reached: ",
            self.optimization_output.lowest_optimization_result.success,
        )
        print("Optimization info.: ", self.optimization_output.message)
        print(
            "Number of optimization iterations: ",
            self.optimization_output.nit,
        )

    def print_compressor_and_pulse_information(
        self, input_field, output_field, transform_limit
    ):
        ratio_before = (
            100
            * np.amax(np.sum(np.abs(input_field) ** 2, axis=0))
            / np.amax(transform_limit)
        )
        abs_spec = np.abs(utils.fft(output_field, axis=-1))
        transform_limit = utils.ifftshift(
            utils.ifft(abs_spec, axis=-1), axes=-1
        )
        transform_limit = np.sum(np.abs(transform_limit) ** 2, axis=0)
        ratio_after = (
            100
            * np.amax(np.sum(np.abs(output_field) ** 2, axis=0))
            / np.amax(transform_limit)
        )

        print("\nPulse compression data\n----------------------")
        print(
            "Grating separation: %.3f mm\nIncident angle: %.3f degrees."
            % (
                1e3 * self.grating_separation,
                float(np.rad2deg(self.input_angle)),
            )
        )
        print(
            "\nPulse peak power with respect to peak power of transform "
            "limit:\n\tBefore compressor: %.2f %%"
            "\n\tAfter compressor: %.2f %%"
            % (ratio_before, ratio_after)
        )


class step_index_fibre_compressor(step_index_passive_fibre):
    """Dispersion-only step-index fibre compressor as in the source."""

    def __init__(
        self,
        g,
        length,
        loss_file,
        Raman_file,
        core_diam,
        NA,
        beat_length,
        n2,
        fR,
        tol,
        Sellmeier_file,
        optimize=True,
        verbose=False,
    ):
        super().__init__(
            g,
            length,
            loss_file,
            Raman_file,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            Sellmeier_file,
        )
        self.optimize = optimize
        self.verbose = verbose

    def propagate(self, pulse):
        input_field = pulse.field.copy()
        pulse.get_transform_limit(input_field)
        transform_limit = pulse.transform_limit.copy()
        if self.optimize:
            if self.verbose:
                print("\nOptimizing the compressor\n-------------------------")

            def func(length):
                return np.abs(
                    (
                        np.amax(transform_limit)
                        - np.amax(
                            np.sum(
                                np.abs(self.apply_operators(length, pulse))
                                ** 2,
                                axis=0,
                            )
                        )
                    )
                ) / np.amax(transform_limit)

            compressor_parameters = [self.L]

            options = {
                "maxiter": 1000,
                "adaptive": True,
                "fatol": 0.001,
                "xatol": 0.001,
            }
            kword = {"method": "Nelder-Mead", "options": options}
            self.optimization_output = opt.basinhopping(
                func,
                compressor_parameters,
                niter=10,
                T=100,
                stepsize=0.5e-3,
                minimizer_kwargs=kword,
            )
            self.L = np.abs(self.optimization_output.x[0])

            pulse.field = self.apply_operators(self.L, pulse)
            if self.verbose:
                self.print_optimization_information()
        else:
            pulse.field = self.apply_operators(self.L, pulse)

        if self.verbose:
            self.print_compressor_and_pulse_information(
                input_field, pulse.field, transform_limit
            )
        if pulse.high_res_samples:
            if len(pulse.high_res_B_integral_samples) > 0:
                pulse.high_res_B_integral_samples.append(
                    pulse.high_res_B_integral_samples[-1]
                )
            else:
                pulse.high_res_B_integral_samples.append(0)
            pulse.high_res_field_samples.append(pulse.field)
            pulse.high_res_rep_rate_samples.append(pulse.repetition_rate)
            pulse.high_res_field_sample_points.append(
                pulse.high_res_sample_interval
            )
        return pulse

    def apply_operators(self, length, pulse):
        field = pulse.field.copy()
        spec = utils.fft(field)
        spec *= np.exp(-1 * self.linear_operator * length)
        field = utils.ifft(spec)
        return field

    def print_optimization_information(self):
        print(
            "Convergence reached: ",
            self.optimization_output.lowest_optimization_result.success,
        )
        print("Optimization info.: ", self.optimization_output.message)
        print(
            "Number of optimization iterations: ",
            self.optimization_output.nit,
        )

    def print_compressor_and_pulse_information(
        self, input_field, output_field, transform_limit
    ):
        ratio_before = (
            100
            * np.amax(np.sum(np.abs(input_field) ** 2, axis=0))
            / np.amax(transform_limit)
        )
        abs_spec = np.abs(utils.fft(output_field, axis=-1))
        transform_limit = utils.ifftshift(
            utils.ifft(abs_spec, axis=-1), axes=-1
        )
        transform_limit = np.sum(np.abs(transform_limit) ** 2, axis=0)
        ratio_after = (
            100
            * np.amax(np.sum(np.abs(output_field) ** 2, axis=0))
            / np.amax(transform_limit)
        )

        print("\nPulse compression data\n----------------------")
        print("Fibre length: %.3f m." % self.L)
        print(
            "\nPulse peak power with respect to peak power of transform "
            "limit:\n\tBefore compressor: %.2f %%"
            "\n\tAfter compressor: %.2f %%"
            % (ratio_before, ratio_after)
        )


class rotated_splice:
    """A splice between PM fibres whose stress rods are rotated."""

    def __init__(self, rotation_angle):
        self.rot_angle = np.deg2rad(rotation_angle)

        self.rot_matrix = np.array(
            (
                (
                    np.cos(self.rot_angle),
                    -1 * np.sin(self.rot_angle),
                ),
                (
                    np.sin(self.rot_angle),
                    np.cos(self.rot_angle),
                ),
            )
        )

    def propagate(self, pulse):
        field = pulse.field.copy()
        field = np.dot(self.rot_matrix, field)
        pulse.field = field
        return pulse


__all__ = ["rotated_splice"]
