"""Faithful GPL-3.0-or-later pyLaserPulse assembly orchestration kernel."""

from __future__ import annotations

import os
from abc import ABC

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from scipy.interpolate import interp1d

from . import base_components as bc
from . import coupling
from . import utils


class assembly(ABC):
    """Partial native assembly surface, before plotting and derived classes."""

    def __init__(
        self,
        grid,
        components,
        name,
        wrap=False,
        high_res_sampling=None,
        plot=False,
        data_directory=None,
        verbose=True,
    ):
        self.grid = grid
        self.make_full_components_list(components, wrap)

        self.sampling = False
        if high_res_sampling:
            self.sampling = True
        self.plot = plot
        self.num_samples = high_res_sampling
        self.name = name
        if self.name is None and self.plot:
            raise ValueError(
                "optical_assemblies.fibre_assembly.name cannot be None if "
                "optical_assemblies.fibre_assembly.plot evaluates to True."
            )
        if self.name is not None and self.plot:
            self.plot_dict = {}

        self.save_data = False
        self.data_directory = data_directory
        if self.data_directory is not None:
            self.directory = self.data_directory + "/" + self.name + "/"
            if not os.path.exists(self.directory):
                os.makedirs(self.directory)
            self.save_data = True
        self.verbose = verbose

        if self.verbose:
            for component in self.components:
                try:
                    component.make_verbose()
                except AttributeError:
                    pass
        else:
            for component in self.components:
                try:
                    component.make_silent()
                except AttributeError:
                    pass

    def make_full_components_list(self, comps, wrap):
        self.components = []
        self.components.append(comps[0])

        for index in range(1, len(comps)):
            names_1 = [
                comps[index - 1].__class__.__name__,
                comps[index - 1].__class__.__base__.__name__,
            ]
            names_2 = [
                comps[index].__class__.__name__,
                comps[index].__class__.__base__.__name__,
            ]

            if (
                any("fibre" in name for name in names_1)
                and any("fibre" in name for name in names_2)
            ):
                inserted = coupling.fibreToFibreCoupling(
                    self.grid,
                    comps[index - 1],
                    comps[index],
                    names_1,
                    names_2,
                )
                self.components.append(inserted)
                self.components.append(comps[index])
            elif (
                any("fibre" in name for name in names_1)
                and any("component" in name for name in names_2)
            ):
                inserted = coupling.freeSpaceToFibreCoupling(
                    self.grid, comps[index - 1]
                )
                self.components.append(inserted)
                self.components.append(comps[index])
            elif (
                any("component" in name for name in names_1)
                and any("fibre" in name for name in names_2)
            ):
                inserted = coupling.freeSpaceToFibreCoupling(
                    self.grid, comps[index]
                )
                self.components.append(inserted)
                self.components.append(comps[index])
            else:
                self.components.append(comps[index])

        if wrap:
            names_1 = [
                comps[-1].__class__.__name__,
                comps[-1].__class__.__base__.__name__,
            ]
            names_2 = [
                comps[0].__class__.__name__,
                comps[0].__class__.__base__.__name__,
            ]

            if (
                any("fibre" in name for name in names_1)
                and any("fibre" in name for name in names_2)
            ):
                inserted = coupling.fibreToFibreCoupling(
                    self.grid,
                    comps[-1],
                    comps[0],
                    names_1,
                    names_2,
                )
                self.components.append(inserted)
            elif (
                any("fibre" in name for name in names_1)
                and any("component" in name for name in names_2)
            ):
                inserted = coupling.freeSpaceToFibreCoupling(
                    self.grid, comps[-1]
                )
                self.components.append(inserted)
            elif (
                any("component" in name for name in names_1)
                and any("fibre" in name for name in names_2)
            ):
                inserted = coupling.freeSpaceToFibreCoupling(
                    self.grid, comps[0]
                )
                self.components.append(inserted)

    def update_pulse_class(self, pulse, field):
        if isinstance(field, list):
            field = np.asarray(field[0])
        pulse.get_chirp(self.grid, field)
        pulse.get_ESD_and_PSD(self.grid, field)
        pulse.get_energy_and_average_power(self.grid, field)

        pulse.energy_spectral_density = np.asarray(
            pulse.energy_spectral_density
        )
        pulse.power_spectral_density = np.asarray(
            pulse.power_spectral_density
        )
        pulse.pulse_energy = np.asarray(pulse.pulse_energy)
        return pulse

    @classmethod
    def _simulate(cls, func):
        def wrapper(self, pulse):
            if self.verbose:
                infostring = "\nSimulating    %s" % self.name
                infostring += "\n" + "-" * len(infostring)
                print(infostring)

            pulse.reset_high_res_sampling()
            pulse = func(self, pulse)
            self.high_res_field_samples = pulse.high_res_field_samples
            self.high_res_rep_rate_samples = (
                pulse.high_res_rep_rate_samples
            )
            self.high_res_field_sample_points = (
                pulse.high_res_field_sample_points
            )
            self.high_res_B_integral_samples = (
                pulse.high_res_B_integral_samples
            )
            return pulse

        return wrapper

    def plot_pulse(self, pulse):
        handles = []
        colours = ["mediumpurple", "seagreen"]
        alphas = [1, 0.55]
        axis_str = [r"$x$", r"$y$"]
        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("Time domain distributions")
        for index, colour in enumerate(colours):
            handle, = ax.semilogy(
                self.grid.time_window * 1e12,
                1e-3 * np.abs(pulse.field[index, :]) ** 2,
                c=colour,
                lw=2,
                label="P(T) " + axis_str[index],
                alpha=alphas[index],
            )
            handles.append(handle)
        ax.set_xlabel(r"$T = t - z/v_{g}$, ps")
        ax.set_ylabel(r"P(T), kW")
        ax.set_xlim(
            [
                1e12 * self.grid.time_window.min(),
                1e12 * self.grid.time_window.max(),
            ]
        )
        fmt = []
        self.plot_dict[self.name + ": time domain distribution"] = (
            ax,
            fmt,
        )

        linestyles = ["-", "-."]
        alphas = [1, 0.55]
        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("Pulse chirps")
        for index, colour in enumerate(colours):
            handle, = ax.plot(
                self.grid.time_window * 1e12,
                1e9 * pulse.chirp[index, :],
                c=colour,
                lw=2,
                label=r"$\lambda (T)$ " + axis_str[index],
                ls=linestyles[index],
                alpha=alphas[index],
            )
            handles.append(handle)
        ax.set_xlabel(r"$T = t - z/v_{g}$, ps")
        ax.set_ylabel(r"$\lambda (T)$, nm")
        ax.set_xlim(
            [
                1e12 * self.grid.time_window.min(),
                1e12 * self.grid.time_window.max(),
            ]
        )
        ax.set_ylim(
            [
                1e9 * self.grid.lambda_window_crop.min(),
                1e9 * self.grid.lambda_window_crop.max(),
            ]
        )
        fmt = []
        self.plot_dict[self.name + ": pulse chirps"] = (ax, fmt)

    def plot_B_integral(self, pulse):
        B = np.asarray(pulse.high_res_B_integral_samples).T

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("Net B integral up to the output of %s" % self.name)
        ax.semilogy(
            np.cumsum(pulse.high_res_field_sample_points),
            B,
            c="mediumpurple",
            lw=2,
        )
        ax.set_xlabel("z, m", fontsize=13)
        ax.set_ylabel("B integral, rad.", fontsize=13)
        ax.set_xlim([0, np.sum(pulse.high_res_field_sample_points)])
        ax.set_ylim([B[np.nonzero(B)].min(), B.max()])
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="mediumpurple", '
            + "alpha=0.33)"
        ]
        self.plot_dict[self.name + ": B integral"] = (ax, fmt)

    def plot_energy_and_average_power(self, pulse):
        energy_samples = np.asarray(
            np.abs(pulse.high_res_field_samples) ** 2
        ).T
        energy_samples = np.sum(energy_samples, axis=1)
        energy_samples = np.sum(energy_samples, axis=0) * self.grid.dt
        power_samples = energy_samples * pulse.high_res_rep_rate_samples

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("Signal energy up to the output of %s" % self.name)
        ax.semilogy(
            np.cumsum(pulse.high_res_field_sample_points),
            1e9 * energy_samples,
            c="slategray",
            lw=2,
        )
        ax.set_xlabel("z, m", fontsize=13)
        ax.set_ylabel("Energy, nJ", fontsize=13)
        ax.set_xlim([0, np.sum(pulse.high_res_field_sample_points)])
        ax.set_ylim(
            [1e9 * energy_samples.min(), 1e9 * energy_samples.max()]
        )
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="slategray", '
            + "alpha=0.33)"
        ]
        self.plot_dict[self.name + ": pulse energy"] = (ax, fmt)

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("Signal power up to the output of %s" % self.name)
        ax.semilogy(
            np.cumsum(pulse.high_res_field_sample_points),
            power_samples,
            c="cornflowerblue",
            lw=2,
        )
        ax.set_xlabel("z, m", fontsize=13)
        ax.set_ylabel("Power, W", fontsize=13)
        ax.set_xlim([0, np.sum(pulse.high_res_field_sample_points)])
        ax.set_ylim([power_samples.min(), power_samples.max()])
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="cornflowerblue", '
            + "alpha=0.33)"
        ]
        self.plot_dict[self.name + ": average power"] = (ax, fmt)

    def plot_pulse_samples(self, pulse):
        time_samples = np.sum(
            np.abs(pulse.high_res_field_samples) ** 2, axis=1
        )
        pulse.get_ESD_and_PSD_from_high_res_field_samples(self.grid)

        Y = np.cumsum(pulse.high_res_field_sample_points)

        d = 1
        if self.grid.points >= 512:
            d = int(self.grid.points / 512)

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title(r"$P(T)$ vs z up to the output of %s" % self.name)
        vmax = time_samples.max()
        vmin = 1e-6 * vmax
        plotted = ax.pcolormesh(
            1e12 * self.grid.time_window[::d],
            Y,
            time_samples[:, ::d],
            cmap="cubehelix_r",
            norm=LogNorm(vmin=vmin, vmax=vmax),
            shading="nearest",
        )
        ax.set_xlabel(r"$T = t - z/v_{g}$, ps")
        ax.set_ylabel(r"Propagated distance, m")

        ax.p = plotted
        ax.colorbar_label = "Power, W"
        fmt = []
        self.plot_dict[self.name + ": Pulse vs z"] = (ax, fmt)

        vmax = np.round(
            10 * np.log10(pulse.high_res_PSD_samples.max()), decimals=1
        )
        norm = Normalize(vmin=vmax - 60, vmax=vmax)

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title(
            "PSD vs "
            + r"$z$"
            + " up to the output of %s \n" % self.name
            + " (neglects light outside of grid.time_window)"
        )
        X = 1e9 * self.grid.lambda_window[::d]
        idx_sort = np.argsort(X)
        X = X[idx_sort]
        C = 10 * np.log10(
            pulse.high_res_PSD_samples[:, ::d][:, idx_sort]
        )
        plotted = ax.pcolormesh(
            X,
            Y,
            C,
            cmap="cubehelix_r",
            norm=norm,
            shading="nearest",
        )
        ax.set_xlabel(r"$\lambda$, nm")
        ax.set_ylabel(r"Propagated distance, m")
        ax.set_xlim(
            [
                self.grid.lambda_window_crop.min() * 1e9,
                self.grid.lambda_window_crop.max() * 1e9,
            ]
        )

        ax.p = plotted
        ax.colorbar_label = "PSD, dBm/nm"
        fmt = []
        self.plot_dict[self.name + ": PSD vs z"] = (ax, fmt)

    def plot_spectra(self, pulse):
        min_y = 1e-6
        handles = []
        integrated_PSD = np.sum(pulse.power_spectral_density, axis=0)

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("PSDs")
        handle_1, = ax.semilogy(
            self.grid.lambda_window * 1e9,
            integrated_PSD,
            c="k",
            ls="--",
            lw=2,
            label="Net PSD",
        )
        handle_2, = ax.semilogy(
            self.grid.lambda_window * 1e9,
            pulse.power_spectral_density[0, :],
            c="mediumseagreen",
            ls="-",
            lw=2,
            label=r"x",
        )
        handle_3, = ax.semilogy(
            self.grid.lambda_window * 1e9,
            pulse.power_spectral_density[1, :],
            c="darkorange",
            ls="-",
            lw=2,
            label=r"y",
        )
        handles.extend([handle_1, handle_2, handle_3])
        ax.set_xlabel("Wavelength, nm", fontsize=13)
        ax.set_ylabel("Power spectral density, mW/nm", fontsize=13)
        max_y = integrated_PSD.max()
        ax.set_ylim([min_y, 4 * max_y])
        ax.set_xlim(
            [1e9 * self.grid.wl_lims[0], 1e9 * self.grid.wl_lims[1]]
        )

        fmt = []
        self.plot_dict[self.name + ": gain fibre, net PSDs"] = (ax, fmt)

    @classmethod
    def saver(cls, method):
        def wrapper(self, pulse, grid):
            pulse.save(self.directory)
            grid.save(self.directory)
            return method(self)

        return wrapper


class passive_assembly(assembly):
    """Passive single-mode fibre assembly with native orchestration."""

    def __init__(
        self,
        grid,
        components,
        name,
        wrap=False,
        high_res_sampling=None,
        plot=False,
        data_directory=None,
        verbose=True,
    ):
        super().__init__(
            grid,
            components,
            name,
            wrap=wrap,
            high_res_sampling=high_res_sampling,
            plot=plot,
            data_directory=data_directory,
            verbose=verbose,
        )

    @assembly._simulate
    def simulate(self, pulse):
        pulse.get_ESD_and_PSD(self.grid, pulse.field)
        self.input_pulse_PSD = pulse.power_spectral_density

        if self.sampling:
            pulse.num_samples = self.num_samples

        if pulse.save_high_res_samples and pulse.save_dir is None:
            raise Exception(
                "pulse.save_dir cannot be NoneType if "
                "pulse.save_high_res_samples == True"
            )

        if self.sampling:
            pulse.high_res_samples = True
            component_locations = [0]

        for value in self.components:
            if self.verbose:
                print("\n" + value.__class__.__name__)
            pulse = value.propagate(pulse)

            if self.sampling:
                location = np.sum(pulse.high_res_field_sample_points)
                if location != component_locations[-1]:
                    component_locations.append(location)

            if np.any(np.isnan(pulse.field)):
                pulse.output.append(np.ones_like(pulse.field) * np.nan)
                return self.update_pulse_class(pulse, pulse.field)
            else:
                pulse.add_OPPM_noise(self.grid, True)
                pulse.get_photon_spectrum(self.grid, pulse.field)

        if self.sampling:
            pulse.high_res_samples = False

        self.update_pulse_class(pulse, pulse.field)

        if self.plot:
            self.plot_spectra(pulse)
            self.plot_pulse(pulse)
            if self.sampling:
                self.plot_B_integral(pulse)
                self.plot_pulse_samples(pulse)
                self.plot_energy_and_average_power(pulse)

        if self.save_data:
            self.save(pulse, self.grid)

        return pulse

    @assembly.saver
    def save(self):
        pass


class sm_fibre_laser(assembly):
    """Single-mode fibre-laser cavity with historical round-trip logic."""

    def __init__(
        self,
        grid,
        components,
        round_trips,
        name,
        round_trip_output_samples=10,
        high_res_sampling=False,
        high_res_sampling_limits=[0, 1],
        high_res_sample_interval=10e-2,
        plot=False,
        data_directory=None,
        verbose=True,
    ):
        super().__init__(
            grid,
            components,
            name,
            wrap=True,
            plot=plot,
            data_directory=data_directory,
            verbose=verbose,
        )
        self.round_trips = round_trips
        self.round_trip_output_samples = round_trip_output_samples
        if round_trip_output_samples > self.round_trips:
            self.round_trip_output_samples = self.round_trips
        self.high_res_sampling = high_res_sampling
        self.high_res_sampling_limits = high_res_sampling_limits
        if self.high_res_sampling_limits[0] < 0:
            self.high_res_sampling_limits[0] = 0
        if self.high_res_sampling_limits[1] > self.round_trips:
            self.high_res_sampling_limits[1] = self.round_trips
        self.high_res_sample_interval = high_res_sample_interval

        for component in self.components:
            if isinstance(component, bc.step_index_active_fibre) or isinstance(
                component, bc.photonic_crystal_active_fibre
            ):
                component.oscillator = True
                component.verbose = self.verbose

    @assembly._simulate
    def simulate(self, pulse):
        pulse.high_res_sample_interval = self.high_res_sample_interval

        if pulse.save_high_res_samples and pulse.save_dir is None:
            raise Exception(
                "pulse.save_dir cannot be NoneType if "
                "pulse.save_high_res_samples == True"
            )

        for index in range(self.round_trips):
            pulse.roundtrip_reset()

            if (
                self.high_res_sampling
                and index == self.high_res_sampling_limits[0]
            ):
                pulse.high_res_samples = True
                component_locations = [0]
            if (
                self.high_res_sampling
                and index == self.high_res_sampling_limits[1]
            ):
                pulse.high_res_samples = False

            for component in self.components:
                pulse = component.propagate(pulse)

                if (
                    self.high_res_sampling
                    and index == self.high_res_sampling_limits[0]
                ):
                    location = np.sum(pulse.high_res_field_sample_points)
                    if location != component_locations[-1]:
                        component_locations.append(location)

                if np.any(np.isnan(pulse.field)):
                    pulse.output.append(np.ones_like(pulse.field) * np.nan)
                    return self.update_pulse_class(pulse, pulse.output)
                else:
                    pulse.add_OPPM_noise(self.grid, True)
                    pulse.get_photon_spectrum(self.grid, pulse.field)

            if index >= self.round_trips - self.round_trip_output_samples:
                pulse.output_samples.append(pulse.output)

            if (
                self.high_res_sampling
                and pulse.save_high_res_samples
                and self.high_res_sampling_limits[0]
                <= index
                <= self.high_res_sampling_limits[1]
            ):
                pulse.save_field(
                    str(index), component_locations=component_locations
                )

        self.update_pulse_class(pulse, pulse.output)

        if self.plot:
            self.plot_spectra(pulse)
            self.plot_pulse(pulse)
            if self.sampling:
                self.plot_B_integral(pulse)
                self.plot_pulse_samples(pulse)
                self.plot_energy_and_average_power(pulse)

        return pulse


class sm_fibre_amplifier(assembly):
    """Single-mode fibre amplifier with the native boundary-value workflow."""

    def __init__(
        self,
        grid,
        components,
        co_ASE=None,
        high_res_sampling=None,
        plot=False,
        name=None,
        data_directory=None,
        verbose=True,
    ):
        super().__init__(
            grid,
            components,
            wrap=False,
            high_res_sampling=high_res_sampling,
            plot=plot,
            name=name,
            data_directory=data_directory,
            verbose=verbose,
        )

        for component in self.components:
            if isinstance(component, bc.step_index_active_fibre) or isinstance(
                component, bc.photonic_crystal_active_fibre
            ):
                self.gain_fibre = component
        if not self.gain_fibre.boundary_value_solver:
            raise ValueError(
                "Full ASE is required for sm_fibre_amplifier simulations."
            )

        if self.sampling:
            if self.gain_fibre.num_steps < self.gain_fibre.L / self.num_samples:
                self.num_samples = self.gain_fibre.num_steps / 10
                if self.num_samples < 2:
                    self.num_samples = 2

        if co_ASE is not None:
            if self.gain_fibre.cladding_pumping:
                co_ASE = self.scale_co_core_ASE(
                    co_ASE, self.gain_fibre.co_core_ASE.omega_window
                )
                self.gain_fibre.co_core_ASE.spectrum += co_ASE
            else:
                co_ASE = self.scale_co_core_ASE(
                    co_ASE, self.gain_fibre.pump.omega_window
                )
                self.gain_fibre.pump.spectrum += co_ASE

    def scale_co_core_ASE(self, spectrum, omega_axis):
        before_g = True
        for component in self.components:
            if isinstance(component, bc.step_index_active_fibre) or isinstance(
                component, bc.photonic_crystal_active_fibre
            ):
                before_g = False
            if before_g:
                try:
                    spectrum = component.propagate_spectrum(spectrum, omega_axis)
                except AttributeError:
                    pass
        return spectrum

    @assembly._simulate
    def simulate(self, pulse):
        pulse.get_ESD_and_PSD(self.grid, pulse.field)
        self.input_pulse_PSD = pulse.power_spectral_density

        if self.sampling:
            pulse.high_res_sample_interval = self.gain_fibre.L / self.num_samples
            pulse.num_samples = self.num_samples

        if pulse.save_high_res_samples and pulse.save_dir is None:
            raise Exception(
                "pulse.save_dir cannot be NoneType if "
                "pulse.save_high_res_samples == True"
            )

        if self.sampling:
            pulse.high_res_samples = True
            component_locations = [0]

        for component in self.components:
            if self.verbose:
                print("\n" + component.__class__.__name__)
            pulse = component.propagate(pulse)

            if isinstance(component, bc.step_index_active_fibre) or isinstance(
                component, bc.photonic_crystal_active_fibre
            ):
                pulse.get_ESD_and_PSD(self.grid, pulse.field)
                self.pulse_PSD_after_gain = pulse.power_spectral_density

            if self.sampling:
                location = np.sum(pulse.high_res_field_sample_points)
                if location != component_locations[-1]:
                    component_locations.append(location)

            if np.any(np.isnan(pulse.field)):
                pulse.output.append(np.ones_like(pulse.field) * np.nan)
                return self.update_pulse_class(pulse, pulse.field)
            pulse.add_OPPM_noise(self.grid, True)
            pulse.get_photon_spectrum(self.grid, pulse.field)

        if self.sampling and pulse.save_high_res_samples:
            pulse.save_field(
                self.filename, component_locations=component_locations
            )

        if self.sampling:
            pulse.high_res_samples = False

        self.update_pulse_class(pulse, pulse.field)

        self.make_co_core_ASE_output_spectra()
        if self.plot:
            self.make_display_spectra(pulse)
            self.plot_spectra(pulse)
            self.plot_pulse(pulse)
            self.plot_inversion()
            self.plot_integration_error()
            if self.sampling:
                self.plot_B_integral(pulse)
                self.plot_change_in_B_over_gain_fibre(pulse)
                self.plot_gain_fibre_spectral_samples(pulse.repetition_rate)
                self.plot_pulse_samples(pulse)
                self.plot_energy_and_average_power(pulse)
                self.plot_pump_powers_over_gain_fibre()
        if self.save_data:
            self.save(pulse, self.grid)
        return pulse

    def make_co_core_ASE_output_spectra(self):
        if self.gain_fibre.cladding_pumping:
            self.co_core_ASE_ESD_output = (
                self.gain_fibre.co_core_ASE.propagated_spectrum.copy()
            )
            omega_axis = self.gain_fibre.co_core_ASE.omega_window.copy()
        else:
            self.co_core_ASE_ESD_output = (
                self.gain_fibre.pump.propagated_spectrum.copy()
            )
            omega_axis = self.gain_fibre.pump.omega_window.copy()

        before_g = True
        for component in self.components:
            if not before_g:
                try:
                    self.co_core_ASE_ESD_output = component.propagate_spectrum(
                        self.co_core_ASE_ESD_output, omega_axis
                    )
                except AttributeError:
                    pass
            if isinstance(component, bc.step_index_active_fibre) or isinstance(
                component, bc.photonic_crystal_active_fibre
            ):
                before_g = False

    def make_display_spectra(self, pulse):
        if self.gain_fibre.cladding_pumping:
            interpolate = interp1d(
                self.gain_fibre.co_core_ASE.lambda_window,
                self.gain_fibre.co_core_ASE.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.co_core_ASE_PSD = interpolate(self.grid.lambda_window)
            self.net_forwards_PSD = self.pulse_PSD_after_gain + self.co_core_ASE_PSD
            interpolate = interp1d(
                self.gain_fibre.counter_core_ASE.lambda_window,
                self.gain_fibre.counter_core_ASE.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.counter_core_ASE_PSD = interpolate(self.grid.lambda_window)
            self.net_backwards_PSD = (
                self.gain_fibre.counter_pulse.power_spectral_density
                + self.counter_core_ASE_PSD
            )
            interpolate = interp1d(
                self.gain_fibre.pump.lambda_window,
                self.gain_fibre.pump.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.forwards_cladding_PSD = interpolate(self.grid.lambda_window)
            interpolate = interp1d(
                self.gain_fibre.counter_pump.lambda_window,
                self.gain_fibre.counter_pump.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.backwards_cladding_PSD = interpolate(self.grid.lambda_window)

            _, self.co_core_ASE_PSD_output = (
                self.gain_fibre.co_core_ASE.get_ESD_and_PSD(
                    self.co_core_ASE_ESD_output, pulse.repetition_rate
                )
            )
            interpolate = interp1d(
                self.gain_fibre.co_core_ASE.lambda_window,
                self.co_core_ASE_PSD_output,
                axis=1,
                fill_value="extrapolate",
            )
            self.net_amplifier_output = pulse.power_spectral_density + interpolate(
                self.grid.lambda_window
            )
        else:
            interpolate = interp1d(
                self.gain_fibre.pump.lambda_window,
                self.gain_fibre.pump.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.core_co_pump_PSD = interpolate(self.grid.lambda_window)
            self.net_forwards_PSD = self.pulse_PSD_after_gain + self.core_co_pump_PSD
            interpolate = interp1d(
                self.gain_fibre.counter_pump.lambda_window,
                self.gain_fibre.counter_pump.propagated_PSD,
                axis=1,
                fill_value="extrapolate",
            )
            self.core_counter_pump_PSD = interpolate(self.grid.lambda_window)
            self.net_backwards_PSD = (
                self.gain_fibre.counter_pulse.power_spectral_density
                + self.core_counter_pump_PSD
            )

            _, self.co_core_ASE_PSD_output = self.gain_fibre.pump.get_ESD_and_PSD(
                self.co_core_ASE_ESD_output, pulse.repetition_rate
            )
            interpolate = interp1d(
                self.gain_fibre.pump.lambda_window,
                self.co_core_ASE_PSD_output,
                axis=1,
                fill_value="extrapolate",
            )
            self.net_amplifier_output = pulse.power_spectral_density + interpolate(
                self.grid.lambda_window
            )

    def plot_spectra(self, pulse):
        min_y = 1e-6
        handles = []
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Gain fibre: net PSDs")
        h1, = axes.semilogy(
            self.grid.lambda_window * 1e9,
            np.sum(self.input_pulse_PSD, axis=0),
            c="mediumseagreen",
            alpha=0.75,
            label="Input",
        )
        h2, = axes.semilogy(
            self.grid.lambda_window * 1e9,
            np.sum(self.net_forwards_PSD, axis=0),
            c="darkorange",
            alpha=0.75,
            label="Co",
        )
        h3, = axes.semilogy(
            self.grid.lambda_window * 1e9,
            np.sum(self.net_backwards_PSD, axis=0),
            c="mediumpurple",
            alpha=0.75,
            label="Counter",
        )
        handles.extend([h1, h2, h3])
        if self.gain_fibre.cladding_pumping:
            h4, = axes.semilogy(
                self.grid.lambda_window * 1e9,
                np.sum(self.forwards_cladding_PSD, axis=0),
                c="darkslateblue",
                alpha=0.75,
                label="Co clad",
            )
            h5, = axes.semilogy(
                self.grid.lambda_window * 1e9,
                np.sum(self.backwards_cladding_PSD, axis=0),
                c="steelblue",
                alpha=0.75,
                label="Counter clad",
            )
            handles.extend([h4, h5])
        axes.set_xlabel("Wavelength, nm", fontsize=13)
        axes.set_ylabel("Power spectral density, mW/nm", fontsize=13)
        max_y = max(
            self.input_pulse_PSD.max(),
            self.net_forwards_PSD.max(),
            self.net_backwards_PSD.max(),
        )
        if self.gain_fibre.cladding_pumping:
            max_y = max(
                max_y,
                self.forwards_cladding_PSD.max(),
                self.backwards_cladding_PSD.max(),
            )
        axes.set_ylim([min_y, 4 * max_y])
        axes.set_xlim([1e9 * self.grid.wl_lims[0], 1e9 * self.grid.wl_lims[1]])
        fmt = []
        self.plot_dict[self.name + ": gain fibre, net PSDs"] = (axes, fmt)

        handles = []
        axis_str = [r"$x$", r"$y$"]
        linestyles = ["-", "-."]
        alphas = [0.55, 1]
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Gain fibre: individual PSDs")
        for index, linestyle in enumerate(linestyles):
            h1, = axes.semilogy(
                self.grid.lambda_window * 1e9,
                self.pulse_PSD_after_gain[index, :],
                ls=linestyle,
                c="mediumseagreen",
                alpha=alphas[index],
                lw=2,
                label="Pulse, " + axis_str[index],
            )
            handles.append(h1)
            if self.gain_fibre.cladding_pumping:
                h2, = axes.semilogy(
                    self.gain_fibre.pump.lambda_window * 1e9,
                    self.gain_fibre.pump.propagated_PSD[index, :],
                    ls=linestyle,
                    c="darkslateblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Co, clad, " + axis_str[index],
                )
                h3, = axes.semilogy(
                    self.gain_fibre.pump.lambda_window * 1e9,
                    self.gain_fibre.counter_pump.propagated_PSD[index, :],
                    ls=linestyle,
                    c="steelblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Counter, clad, " + axis_str[index],
                )
                h4, = axes.semilogy(
                    self.gain_fibre.co_core_ASE.lambda_window * 1e9,
                    self.gain_fibre.co_core_ASE.propagated_PSD[index, :],
                    c="darkorange",
                    alpha=alphas[index],
                    lw=2,
                    label="Co ASE, " + axis_str[index],
                )
                h5, = axes.semilogy(
                    self.gain_fibre.counter_core_ASE.lambda_window * 1e9,
                    self.gain_fibre.counter_core_ASE.propagated_PSD[index, :],
                    ls=linestyle,
                    c="mediumpurple",
                    alpha=alphas[index],
                    lw=2,
                    label="Counter ASE, " + axis_str[index],
                )
                handles.extend([h2, h3, h4, h5])
            else:
                h6, = axes.semilogy(
                    self.gain_fibre.pump.lambda_window * 1e9,
                    self.gain_fibre.pump.propagated_PSD[index, :],
                    ls=linestyle,
                    c="darkslateblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Co pump, " + axis_str[index],
                )
                h7, = axes.semilogy(
                    self.gain_fibre.counter_pump.lambda_window * 1e9,
                    self.gain_fibre.counter_pump.propagated_PSD[index, :],
                    ls=linestyle,
                    c="steelblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Counter pump, " + axis_str[index],
                )
                handles.extend([h6, h7])
        axes.set_xlabel("Wavelength, nm", fontsize=13)
        axes.set_ylabel("Power spectral density, mW/nm", fontsize=13)
        max_y = self.pulse_PSD_after_gain.max()
        if self.gain_fibre.cladding_pumping:
            max_y = max(
                max_y,
                self.forwards_cladding_PSD.max(),
                self.backwards_cladding_PSD.max(),
                self.co_core_ASE_PSD.max(),
                self.counter_core_ASE_PSD.max(),
            )
        else:
            max_y = max(
                max_y,
                self.core_co_pump_PSD.max(),
                self.core_counter_pump_PSD.max(),
            )
        axes.set_ylim([min_y, 2 * max_y])
        xmin = min(self.grid.wl_lims[0], self.gain_fibre.pump.lambda_lims[0])
        xmax = max(self.grid.wl_lims[1], self.gain_fibre.pump.lambda_lims[1])
        axes.set_xlim([1e9 * xmin, 1e9 * xmax])
        fmt = []
        self.plot_dict[self.name + ": gain fibre, individual PSDs"] = (axes, fmt)

        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Net amplifier output")
        for index, linestyle in enumerate(linestyles):
            axes.semilogy(
                self.grid.lambda_window * 1e9,
                pulse.power_spectral_density[index, :],
                ls=linestyle,
                c="mediumseagreen",
                alpha=alphas[index],
                lw=2,
                label="Pulse, " + axis_str[index],
            )
            if self.gain_fibre.cladding_pumping:
                axes.semilogy(
                    self.gain_fibre.co_core_ASE.lambda_window * 1e9,
                    self.co_core_ASE_PSD_output[index, :],
                    ls=linestyle,
                    c="darkslateblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Co core, " + axis_str[index],
                )
            else:
                axes.semilogy(
                    self.gain_fibre.pump.lambda_window * 1e9,
                    self.co_core_ASE_PSD_output[index, :],
                    ls=linestyle,
                    c="darkslateblue",
                    alpha=alphas[index],
                    lw=2,
                    label="Co core, " + axis_str[index],
                )
            axes.semilogy(
                self.grid.lambda_window * 1e9,
                self.net_amplifier_output[index, :],
                ls=linestyle,
                c="darkorange",
                alpha=alphas[index],
                lw=2,
                label="Net, " + axis_str[index],
            )
        axes.set_xlabel("Wavelength, nm", fontsize=13)
        axes.set_ylabel("Power spectral density, mW/nm", fontsize=13)
        axes.set_ylim([min_y, 2 * self.net_amplifier_output.max()])
        xmin = min(self.grid.wl_lims[0], self.gain_fibre.pump.lambda_lims[0])
        xmax = max(self.grid.wl_lims[1], self.gain_fibre.pump.lambda_lims[1])
        axes.set_xlim([1e9 * xmin, 1e9 * xmax])
        fmt = []
        self.plot_dict[self.name + ": net amplifier output"] = (axes, fmt)

    def plot_inversion(self):
        z = np.linspace(
            0, self.gain_fibre.L, len(self.gain_fibre.inversion_vs_distance)
        )
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Inversion profile")
        axes.plot(z, self.gain_fibre.inversion_vs_distance, c="indianred")
        axes.set_xlim([0, self.gain_fibre.L])
        axes.set_ylim([0, 100])
        axes.set_xlabel("z, m", fontsize=13)
        axes.set_ylabel("Population inversion, %", fontsize=13)
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="indianred", alpha=0.33)'
        ]
        self.plot_dict[self.name + ": gain fibre, inversion profile"] = (
            axes,
            fmt,
        )

    def plot_integration_error(self):
        length = len(self.gain_fibre.boundary_value_solver_ESD_optimization_loss)
        field_length = len(
            self.gain_fibre.boundary_value_solver_field_optimization_loss
        )
        maximum = max(
            self.gain_fibre.boundary_value_solver_ESD_optimization_loss.max(),
            self.gain_fibre.boundary_value_solver_field_optimization_loss.max(),
        )
        minimum = min(
            self.gain_fibre.boundary_value_solver_ESD_optimization_loss.min(),
            self.gain_fibre.boundary_value_solver_field_optimization_loss.min(),
        )

        ESD_err_ax = np.arange(0, length, 1)
        field_err_ax = np.arange(
            ESD_err_ax.max() + 1, ESD_err_ax.max() + field_length + 1, 1
        )
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Full ASE optimization loss")
        h1, = axes.semilogy(
            ESD_err_ax,
            self.gain_fibre.boundary_value_solver_ESD_optimization_loss,
            "o",
            ms=6,
            c="cornflowerblue",
            markeredgecolor="k",
            label="ESD",
        )
        h2, = axes.semilogy(
            field_err_ax,
            self.gain_fibre.boundary_value_solver_field_optimization_loss,
            "o",
            ms=6,
            c="darkorange",
            markeredgecolor="k",
            label="Field",
        )
        axes.plot(
            [ESD_err_ax.max(), ESD_err_ax.max()],
            [0, 1.1 * maximum],
            ls="--",
            c="k",
            alpha=0.75,
        )
        axes.set_xlabel("Iteration", fontsize=13)
        axes.set_ylabel("Error", fontsize=13)
        axes.fill_between(
            [-0.5, ESD_err_ax.max()],
            0,
            1.1 * maximum,
            color="cornflowerblue",
            alpha=0.2,
            edgecolor=None,
        )
        axes.fill_between(
            [ESD_err_ax.max(), field_err_ax.max() + 0.5],
            0,
            1.1 * maximum,
            color="darkorange",
            alpha=0.2,
            edgecolor=None,
        )
        axes.set_ylim([minimum, 1.1 * maximum])
        axes.set_xlim([-0.5, field_err_ax.max() + 0.5])

        ESD_err_ax_max_str = str(ESD_err_ax.max())
        field_err_ax_max_str = str(field_err_ax.max() + 0.5)
        max_str = str(1.1 * maximum)
        fmt = [
            "axes.fill_between([-0.5,"
            + ESD_err_ax_max_str
            + "] , 0, "
            + max_str
            + ", color='cornflowerblue', alpha=0.2, edgecolor=None)",
            "axes.fill_between(["
            + ESD_err_ax_max_str
            + ", "
            + field_err_ax_max_str
            + "], 0, "
            + max_str
            + ", color='darkorange', alpha=0.2, edgecolor=None)",
            "self.fb1, = plotWidget.canvas.axes.fill("
            "np.nan, np.nan, 'cornflowerblue', alpha=0.2, label='ESD')",
            "self.fb2, = plotWidget.canvas.axes.fill("
            "np.nan, np.nan, 'darkorange', alpha=0.2, label='Field')",
            "axes.legend([(self.fb1, ax.get_legend_handles_labels()[0][0]),"
            "(self.fb2, ax.get_legend_handles_labels()[0][1])],"
            " ['ESD', 'Field'])",
        ]
        self.plot_dict[self.name + ": full ASE optimization loss"] = (axes, fmt)

    def plot_gain_fibre_spectral_samples(self, rep_rate):
        samples = np.sum(self.gain_fibre.spectral_samples, axis=1)
        self.net_co_PSD_samples = np.zeros(
            (len(self.gain_fibre.dz_samples), self.grid.points)
        )
        self.net_counter_PSD_samples = 1e-80 * np.ones_like(
            self.net_co_PSD_samples
        )
        for key in self.gain_fibre.stacks.slices.keys():
            interpolate = interp1d(
                self.gain_fibre.stacks.lambda_window[
                    self.gain_fibre.stacks.slices[key]
                ],
                samples[:, self.gain_fibre.stacks.slices[key]],
                axis=1,
                fill_value="extrapolate",
            )
            spectrum = interpolate(self.grid.lambda_window)
            spectrum[spectrum < 0] = np.amin(np.abs(spectrum))
            if key.startswith("co_"):
                self.net_co_PSD_samples += utils.get_ESD_and_PSD(
                    self.grid.lambda_window, spectrum, rep_rate
                )[1]
            elif key.startswith("counter_"):
                self.net_counter_PSD_samples += utils.get_ESD_and_PSD(
                    self.grid.lambda_window, spectrum, rep_rate
                )[1]

        decimation = 1
        if self.grid.points >= 512:
            decimation = int(self.grid.points / 512)

        positions = np.cumsum(self.gain_fibre.dz_samples)
        vmax = np.round(
            10
            * np.log10(
                max(
                    self.net_co_PSD_samples.max(),
                    self.net_counter_PSD_samples.max(),
                )
            ),
            decimals=1,
        )
        norm = Normalize(vmin=vmax - 60, vmax=vmax)
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Co light, gain fibre")
        wavelengths = 1e9 * self.grid.lambda_window[::decimation]
        sorted_indices = np.argsort(wavelengths)
        wavelengths = wavelengths[sorted_indices]
        colours = 10 * np.log10(
            self.net_co_PSD_samples[:, ::decimation][:, sorted_indices]
        )
        mesh = axes.pcolormesh(
            wavelengths,
            positions,
            colours,
            cmap="cubehelix_r",
            norm=norm,
            shading="nearest",
        )
        axes.set_xlabel("Wavelength, nm")
        axes.set_ylabel("Position along the gain fibre, m")
        axes.set_xlim(
            [
                self.grid.lambda_window_crop.min() * 1e9,
                self.grid.lambda_window_crop.max() * 1e9,
            ]
        )
        axes.p = mesh
        axes.colorbar_label = "PSD, dBm/nm"
        fmt = []
        self.plot_dict[self.name + ": Co-PSD vs z, gain fibre"] = (axes, fmt)

        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Counter light, gain fibre")
        wavelengths = 1e9 * self.grid.lambda_window[::decimation]
        sorted_indices = np.argsort(wavelengths)
        wavelengths = wavelengths[sorted_indices]
        colours = 10 * np.log10(
            self.net_counter_PSD_samples[:, ::decimation][:, sorted_indices]
        )
        mesh = axes.pcolormesh(
            wavelengths,
            positions,
            colours,
            cmap="cubehelix_r",
            norm=norm,
            shading="nearest",
        )
        axes.set_xlabel("Wavelength, nm")
        axes.set_ylabel("Position along the gain fibre, m")
        axes.set_xlim(
            [
                self.grid.lambda_window_crop.min() * 1e9,
                self.grid.lambda_window_crop.max() * 1e9,
            ]
        )
        axes.p = mesh
        axes.colorbar_label = "PSD, dBm/nm"
        fmt = []
        self.plot_dict[
            self.name + ": Counter-propagating spectrum vs z, gain fibre"
        ] = (axes, fmt)

    def plot_change_in_B_over_gain_fibre(self, pulse):
        B = np.asarray(self.gain_fibre.B_samples).T
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Increase in B integral over the gain fibre")
        axes.semilogy(
            np.cumsum(self.gain_fibre.dz_samples),
            B,
            c="mediumaquamarine",
            lw=2,
        )
        axes.set_xlabel("z, m", fontsize=13)
        axes.set_ylabel("B integral, rad.", fontsize=13)
        axes.set_xlim([0, self.gain_fibre.L])
        axes.set_ylim([B.min(), B.max()])
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="mediumaquamarine", '
            + "alpha=0.33)"
        ]
        self.plot_dict[self.name + ": B integral over gain fibre"] = (axes, fmt)

    def plot_pump_powers_over_gain_fibre(self):
        co_power = []
        num_samples = self.gain_fibre.pump.high_res_samples.shape[0]
        for index in range(num_samples):
            co_power.append(
                np.sum(
                    self.gain_fibre.pump.high_res_samples[index, :, :]
                    * self.gain_fibre.pump.d_wl
                    * 1e6
                )
            )
        co_power = np.asarray(co_power)
        max_power = np.amax(co_power)
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.set_title("Power in the pump & ASE channels\nover the gain fibre")
        axes.plot(np.cumsum(self.gain_fibre.dz_samples), co_power, c="seagreen")
        axes.set_xlabel("z, m", fontsize=13)
        axes.set_ylabel("Power, W", fontsize=13)
        axes.yaxis.label.set_color("seagreen")
        axes.set_xlim([0, self.gain_fibre.L])
        fmt = [
            "axes.fill_between(ax.lines[0].get_data()[0], 0, "
            + 'ax.lines[0].get_data()[1], color="seagreen", '
            + "alpha=0.33)"
        ]
        legend_fmt = "axes.legend(['Co'"
        if self.gain_fibre.boundary_value_solver:
            counter_power = []
            num_samples = self.gain_fibre.counter_pump.high_res_samples.shape[0]
            for index in range(num_samples):
                counter_power.append(
                    np.sum(
                        self.gain_fibre.counter_pump.high_res_samples[index, :, :]
                        * self.gain_fibre.counter_pump.d_wl
                        * 1e6
                    )
                )
            counter_power = np.asarray(counter_power)
            axes.plot(
                np.cumsum(self.gain_fibre.dz_samples),
                counter_power,
                c="darkorchid",
            )
            legend_fmt += ", 'Counter'"
            fmt.append(
                "axes.fill_between(ax.lines[1].get_data()[0], 0, "
                + 'ax.lines[1].get_data()[1], color="darkorchid", '
                + "alpha=0.33)"
            )
            if np.amax(counter_power) > np.amax(co_power):
                max_power = np.amax(counter_power)
        axes.set_ylim([0, 1.1 * max_power])
        legend_fmt += "])"
        fmt.append(legend_fmt)
        self.plot_dict[self.name + ": Pump and ASE power over gain fibre"] = (
            axes,
            fmt,
        )

    @assembly.saver
    def save(self):
        z = np.linspace(
            0, self.gain_fibre.L, len(self.gain_fibre.inversion_vs_distance)
        )
        savez_dict = dict()
        if self.gain_fibre.cladding_pumping:
            savez_dict = {
                "sample_points": z,
                "boundary_value_solver_ESD_optimization_loss": self.gain_fibre.boundary_value_solver_ESD_optimization_loss,
                "boundary_value_solver_field_optimization_loss": self.gain_fibre.boundary_value_solver_field_optimization_loss,
                "inversion_vs_distance": self.gain_fibre.inversion_vs_distance,
                "net_co_PSD": self.net_forwards_PSD,
                "net_counter_PSD": self.net_backwards_PSD,
                "co_cladding_PSD": self.forwards_cladding_PSD,
                "counter_cladding_PSD": self.backwards_cladding_PSD,
                "co_core_ASE_ESD_output": self.co_core_ASE_ESD_output,
                "pump_points": self.gain_fibre.pump.points,
                "pump_wl_lims": self.gain_fibre.pump.lambda_lims,
                "pump_lambda_window": self.gain_fibre.pump.lambda_window,
            }
            if self.sampling:
                savez_dict["net_co_PSD_samples"] = self.net_co_PSD_samples
                savez_dict["net_counter_PSD_samples"] = (
                    self.net_counter_PSD_samples
                )
                savez_dict["co_pump_PSD_samples"] = np.sum(
                    self.gain_fibre.pump.high_res_samples, axis=1
                )[1::, :]
                savez_dict["counter_pump_PSD_samples"] = np.sum(
                    self.gain_fibre, counter_pump.high_res_samples, axis=1
                )[1::, :]
        else:
            savez_dict = {
                "sample_points": z,
                "boundary_value_solver_ESD_optimization_loss": self.gain_fibre.boundary_value_solver_ESD_optimization_loss,
                "boundary_value_solver_field_optimization_loss": self.gain_fibre.boundary_value_solver_field_optimization_loss,
                "inversion_vs_distance": self.gain_fibre.inversion_vs_distance,
                "net_co_PSD": self.net_forwards_PSD,
                "net_counter_PSD": self.net_backwards_PSD,
                "co_core_ASE_ESD_output": self.co_core_ASE_ESD_output,
                "pump_points": self.gain_fibre.pump.points,
                "pump_wl_lims": self.gain_fibre.pump.lambda_lims,
                "pump_lambda_window": self.gain_fibre.pump.lambda_window,
            }
            if self.sampling:
                savez_dict["net_co_PSD_samples"] = self.net_co_PSD_samples
                savez_dict["net_counter_PSD_samples"] = (
                    self.net_counter_PSD_samples
                )
                savez_dict["co_pump_PSD_samples"] = np.sum(
                    self.gain_fibre.pump.high_res_samples, axis=1
                )[1::, :]
                savez_dict["counter_pump_PSD_samples"] = np.sum(
                    self.gain_fibre.counter_pump.high_res_samples, axis=1
                )[1::, :]
        np.savez(self.directory + "optical_assembly.npz", **savez_dict)


__all__ = [
    "assembly",
    "passive_assembly",
    "sm_fibre_laser",
    "sm_fibre_amplifier",
]
