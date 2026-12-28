"""Faithful GPL-3.0-or-later coherence helper from ``pyLaserPulse.pulse``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import combinations
import os

import numpy as np
import scipy.constants as const
from scipy.interpolate import RegularGridInterpolator

from . import exceptions as excpts
from . import utils


def complex_first_order_degree_of_coherence(
    grid, pulse_objects, decimate=True
):
    spectra = [utils.fft(po.field) for po in pulse_objects]
    if grid.points > 2**12 and decimate:
        decimation = int(grid.points / 2**12)
        spectra = [s[:, ::decimation] for s in spectra]
        lw = grid.lambda_window[::decimation]
    else:
        lw = grid.lambda_window
    spectra = np.asarray(spectra)

    num_spectra = len(pulse_objects)
    index = np.linspace(0, num_spectra - 1, num_spectra)
    index = np.array(list(combinations(index, 2)), dtype=int)

    ensemble = spectra[index, :, :]
    numerator = np.mean(
        np.conjugate(ensemble[:, 0, :, :]) * ensemble[:, 1, :, :], 0
    )
    denominator = np.sqrt(
        np.mean(np.abs(ensemble[:, 0, :, :]) ** 2, 0)
        * np.mean(np.abs(ensemble[:, 1, :, :]) ** 2, 0)
    )
    CFODC = utils.fftshift(np.abs(numerator / denominator), axes=1)
    return CFODC, lw


class _pulse_base(ABC):
    def __init__(
        self,
        grid,
        repetition_rate,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        self.repetition_rate = repetition_rate
        self.pulse_spacing = 1 / self.repetition_rate
        self.initial_delay = initial_delay

        self.ASE_scaling = grid.t_range * self.repetition_rate
        if self.pulse_spacing < grid.t_range:
            raise ValueError(
                "The pulse-to-pulse time interval cannot be less than"
                " the span of the temporal grid.\n Please either decrease"
                " the repetition rate or widen grid.time_window."
            )

        self.output_samples = []
        self.field_samples = []
        self.output = []

        self.field = np.array((), dtype=np.complex128)
        self.high_res_samples = high_res_sampling
        self.high_res_sample_interval = 10e-2
        self.num_samples = None
        self.high_res_field_samples = []
        self.high_res_rep_rate_samples = []
        self.high_res_field_sample_points = []
        self.save_high_res_samples = save_high_res_samples
        self.high_res_B_integral_samples = []
        self.save_dir = save_dir
        self.autocorrelation = None
        self.trans_lim_autocorrelation = None
        self.dz = 1e-9

    def reset_high_res_sampling(self):
        self.high_res_field_samples = []
        self.high_res_rep_rate_samples = []
        self.high_res_field_sample_points = []
        self.high_res_B_integral_samples = []

    @abstractmethod
    def make_pulse(self):
        raise NotImplementedError

    def _roll_along_time_axis(self, grid):
        roll_idx, _ = utils.find_nearest(self.initial_delay, grid.time_window)
        roll_idx -= grid.midpoint
        self.field = np.roll(self.field, roll_idx)

    def add_OPPM_noise(self, grid, topup=False, noise_seed=None):
        n = np.size(self.field)
        uniform_random = None

        if noise_seed is None:
            uniform_random = np.random.rand(n).reshape(self.field.shape)
        else:
            uniform_random = noise_seed

        phase = np.exp(-2j * np.pi * uniform_random)

        A_OPPM = np.zeros((2, grid.points), dtype=np.complex128)
        try:
            A_OPPM[:, grid.sim_idx] = np.sqrt(
                const.hbar * grid.omega_window_crop / (4 * grid.df)
            )
        except AttributeError:
            A_OPPM = np.sqrt(
                const.hbar * grid.omega_window / (4 * grid.df)
            )[None, :].repeat(2, axis=0)
        A_OPPM = A_OPPM * phase

        if topup:
            spec = utils.fft(self.field, axis=-1)
            abs_spec = spec.real**2 + spec.imag**2
            abs_A_OPPM = utils.ifftshift(A_OPPM.real**2 + A_OPPM.imag**2)
            idx = abs_spec * grid.dt**2 / (2 * np.pi) < abs_A_OPPM
            spec[idx] += (
                utils.ifftshift(A_OPPM, axes=-1)[idx]
                * grid.dOmega
                / np.sqrt(2 * np.pi)
            )
            self.field = utils.ifft(spec, axis=-1)
        else:
            self.field += (
                utils.ifft(utils.ifftshift(A_OPPM, axes=-1), axis=-1)
                * grid.dOmega
                / np.sqrt(2 * np.pi)
            )

    def get_ESD_and_PSD(self, grid, field):
        spectra = utils.fftshift(utils.fft(field, axis=-1), axes=-1)
        spectra *= grid.dt / np.sqrt(2 * np.pi)
        self.energy_spectral_density = (
            np.abs(spectra) ** 2
            * 2
            * np.pi
            * const.c
            / grid.lambda_window**2
        )
        self.power_spectral_density = (
            self.energy_spectral_density * self.repetition_rate
        )
        self.power_spectral_density *= 1e-6

    def get_ESD_and_PSD_from_spectrum(self, grid, spectrum):
        (
            self.energy_spectral_density,
            self.power_spectral_density,
        ) = utils.get_ESD_and_PSD(
            grid.lambda_window, spectrum, self.repetition_rate
        )

    def get_ESD_and_PSD_from_high_res_field_samples(self, grid):
        hrfs = np.asarray(self.high_res_field_samples)
        spectra = utils.fftshift(utils.fft(hrfs, axis=-1), axes=-1)
        spectra *= grid.dt / np.sqrt(2 * np.pi)

        spectra[np.abs(spectra) ** 2 <= 0] = utils.arbsmall
        self.high_res_ESD_samples = (
            np.abs(spectra) ** 2
            * 2
            * np.pi
            * const.c
            / grid.lambda_window**2
        )
        self.high_res_ESD_samples = np.sum(
            self.high_res_ESD_samples, axis=1
        )
        self.high_res_PSD_samples = (
            self.high_res_ESD_samples.T * self.high_res_rep_rate_samples
        )
        self.high_res_PSD_samples = 1e-6 * self.high_res_PSD_samples.T

    def get_photon_spectrum(self, grid, field):
        spectra = utils.fftshift(utils.fft(field, axis=-1), axes=-1)
        spectra *= grid.dt / np.sqrt(2 * np.pi)
        abs_spectra = spectra.real**2 + spectra.imag**2
        self.photon_spectrum = abs_spectra / grid.energy_window
        self.photon_spectrum *= np.gradient(grid.omega_window)[None, :].repeat(
            2, axis=0
        )
        self.photon_spectrum = utils.ifftshift(
            self.photon_spectrum, axes=-1
        )
        if not np.any(np.isnan(self.photon_spectrum)):
            self.photon_spectrum = self.photon_spectrum.astype(int)
        self.photon_spectrum[self.photon_spectrum < 1] = 1

    def get_transform_limit(self, field):
        abs_spec = np.abs(utils.fft(field, axis=-1))
        self.transform_limit = utils.ifftshift(
            utils.ifft(abs_spec, axis=-1), axes=-1
        )
        self.transform_limit = np.sum(
            np.abs(self.transform_limit) ** 2, axis=0
        )

    def get_autocorrelation(self, field, polarization_attenuation):
        p = np.abs(field[0, :]) ** 2 + np.abs(
            polarization_attenuation * field[1, :]
        ) ** 2
        self.autocorrelation = np.correlate(p, p, mode="same")
        self.get_transform_limit(field)
        self.trans_lim_autocorrelation = np.correlate(
            self.transform_limit, self.transform_limit, mode="same"
        )
        self.autocorrelation /= np.amax(self.trans_lim_autocorrelation)
        self.trans_lim_autocorrelation /= np.amax(
            self.trans_lim_autocorrelation
        )

    def get_energy_and_average_power(self, grid, field):
        self.pulse_energy = None

        field = np.asarray(field)
        if len(np.shape(field)) == 2:
            self.pulse_energy = np.sum(np.abs(field) ** 2) * grid.dt
        else:
            self.pulse_energy = (
                np.sum(np.sum(np.abs(field) ** 2, axis=1), axis=1) * grid.dt
            )
        self.average_power = self.pulse_energy * self.repetition_rate

    def get_chirp(self, grid, field):
        phase = np.unwrap(np.angle(field), axis=1)
        self.chirp = 2 * np.pi * const.c / (
            grid.omega_c + np.gradient(phase, grid.dt, axis=1)
        )

    def roundtrip_reset(self):
        self.output = []
        self.high_res_field_samples = []
        self.high_res_field_sample_points = []

    def update_high_res_samples(self, field_samples, B_samples, sample_points):
        rep_rate_samples = [self.repetition_rate] * len(sample_points)
        self.high_res_rep_rate_samples += rep_rate_samples
        self.high_res_field_samples += field_samples
        self.high_res_B_integral_samples += B_samples
        self.high_res_field_sample_points += sample_points

    def interpolate_onto_another_grid(
        self, old_grid, new_grid, initial_delay=0
    ):
        if new_grid.points < old_grid.points:
            raise excpts.PulseDecimationError(
                "pulse.interpolate_onto_another_grid is not intended for "
                "decimation. old_grid.points must be less than "
                "new_grid.points."
            )
        new_field = np.zeros((2, new_grid.points), dtype=np.complex128)

        for i in range(2):
            interper = RegularGridInterpolator(
                (old_grid.time_window,),
                np.squeeze(self.field[i, :]),
                method="cubic",
                bounds_error=False,
                fill_value=0,
            )
            new_field[i, :] = interper(new_grid.time_window)
        self.field = new_field

        mask = np.ones((new_grid.points), dtype=bool)
        idx_max, _ = utils.find_nearest(
            old_grid.lambda_window_crop.min(), new_grid.lambda_window
        )
        idx_min, _ = utils.find_nearest(
            old_grid.lambda_window_crop.max(), new_grid.lambda_window
        )
        mask[idx_min:idx_max] = False
        mask = utils.fftshift(mask)
        self.field = utils.fft(self.field, axis=1)
        self.field[:, mask] = 0
        self.field = utils.ifft(self.field, axis=1)

        self.add_OPPM_noise(new_grid, topup=True)
        self.get_ESD_and_PSD(new_grid, self.field)
        self.get_photon_spectrum(new_grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(new_grid, self.field)

        self.initial_delay = initial_delay
        self._roll_along_time_axis(new_grid)

    def save(self, directory):
        np.savez(
            directory + "pulse.npz",
            field=self.field,
            output=self.output,
            power_spectral_density=self.power_spectral_density,
            energy_spectral_density=self.energy_spectral_density,
            repetition_rate=self.repetition_rate,
            sample_points=np.cumsum(self.high_res_field_sample_points),
            field_samples=self.high_res_field_samples,
            rep_rate_samples=self.high_res_rep_rate_samples,
            B_integral_samples=self.high_res_B_integral_samples,
        )


class pulse(_pulse_base):
    def __init__(
        self,
        duration,
        P_0,
        pulse_shape,
        repetition_rate,
        grid,
        order=2,
        chirp=0,
        quantum_noise_seed=None,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        super().__init__(
            grid,
            repetition_rate,
            high_res_sampling=high_res_sampling,
            save_high_res_samples=save_high_res_samples,
            save_dir=save_dir,
            initial_delay=initial_delay,
        )
        self.make_pulse(
            grid, pulse_shape, P_0, duration, order=order, chirp=chirp
        )
        self.add_OPPM_noise(grid, noise_seed=quantum_noise_seed)
        self.get_ESD_and_PSD(grid, self.field)
        self.get_photon_spectrum(grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(grid, self.field)
        self._roll_along_time_axis(grid)

    def make_pulse(self, grid, pulse_shape, P_0, duration, order=2, chirp=0):
        base_pulse = np.zeros(grid.points)

        if pulse_shape == "Gauss":
            if order < 2:
                raise ValueError(
                    "kwarg 'order' must be greater than or equal to 2."
                )

            if (order % 2) != 0:
                raise ValueError("kwarg 'order' must be even.")
            base_pulse = np.exp(
                -2 * np.log(2) * (grid.time_window / duration) ** order,
                dtype=np.complex128,
            )
            base_pulse *= np.exp(
                2j
                * np.log(2)
                * chirp
                * (grid.time_window / duration) ** 2
            )
        elif pulse_shape == "sech":
            base_pulse = 1 / np.power(
                np.cosh(grid.time_window / (duration / 1.76)),
                1 - 1j * chirp,
                dtype=complex,
            )
            base_pulse[np.isnan(base_pulse)] = 0
        else:
            raise ValueError("pulse_shape must be 'Gauss' or 'sech'")

        self.field = np.sqrt(P_0) * base_pulse[:, None].repeat(2, axis=1)
        self.field = self.field.T


class pulse_from_measured_PSD(_pulse_base):
    def __init__(
        self,
        grid,
        spectrum_file,
        beta_2,
        repetition_rate,
        spec_threshold,
        P_0,
        quantum_noise_seed=None,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        super().__init__(
            grid,
            repetition_rate,
            high_res_sampling=high_res_sampling,
            save_high_res_samples=save_high_res_samples,
            save_dir=save_dir,
            initial_delay=initial_delay,
        )
        self.make_pulse(grid, spectrum_file, spec_threshold, beta_2, P_0)
        self.add_OPPM_noise(grid, noise_seed=quantum_noise_seed)
        self.get_ESD_and_PSD(grid, self.field)
        self.get_photon_spectrum(grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(grid, self.field)
        self._roll_along_time_axis(grid)

    def make_pulse(self, grid, spectrum_file, spec_threshold, beta_2, P_0):
        spec = utils.interpolate_data_from_file(
            spectrum_file,
            grid.lambda_window * 1e9,
            1,
            1,
            input_log=True,
            fill_value=0,
        )

        spec -= spec_threshold
        spec[spec < 0] = 0
        psf = np.exp(
            -2 * np.log(2) * grid.omega**2 / (10 * grid.dOmega**2)
        )
        spec = np.abs(utils.fft_convolve(spec, psf))
        spec = np.sqrt(spec)
        spec = spec * utils.ifftshift(
            np.exp(1j * beta_2 * grid.omega**2 / 2)
        )
        self.field = utils.ifftshift(utils.ifft(spec))
        self.field = self.field[:, None].repeat(2, axis=1)
        self.field /= np.sqrt(np.amax(np.abs(self.field) ** 2))
        self.field *= np.sqrt(P_0)
        self.field = self.field.T


class pulse_from_pyLaserPulse_simulation(_pulse_base):
    def __init__(
        self,
        grid,
        data_directory,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        self.filename = str()
        self.pulse_data = dict()
        if not data_directory.endswith(os.sep):
            self.filename = data_directory + os.sep + "pulse.npz"
            self.pulse_data = np.load(self.filename)
        else:
            self.filename = data_directory + "pulse.npz"
            self.pulse_data = np.load(self.filename)
        rr = float(self.pulse_data["repetition_rate"])
        super().__init__(
            grid,
            rr,
            high_res_sampling=high_res_sampling,
            save_high_res_samples=save_high_res_samples,
            save_dir=save_dir,
            initial_delay=initial_delay,
        )
        self.make_pulse(self.pulse_data)
        self.get_ESD_and_PSD(grid, self.field)
        self.get_photon_spectrum(grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(grid, self.field)
        self._roll_along_time_axis(grid)

    def make_pulse(self, pulse_data):
        self.field = pulse_data["field"]

    def load_high_res_sample_data(self):
        try:
            self.high_res_B_integral_samples = self.pulse_data[
                "B_integral_samples"
            ]
            self.high_res_field_samples = self.pulse_data["field_samples"]
            self.high_res_rep_rate_samples = self.pulse_data[
                "rep_rate_samples"
            ]
            self.high_res_field_sample_points = self.pulse_data[
                "sample_points"
            ]
        except KeyError as error:
            message = (
                self.filename
                + " contains no high resolution sampling data"
            )
            raise KeyError(message) from error


class pulse_from_text_data(_pulse_base):
    def __init__(
        self,
        grid,
        file,
        P_0,
        repetition_rate,
        quantum_noise_seed=None,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        super().__init__(
            grid,
            repetition_rate,
            high_res_sampling=high_res_sampling,
            save_high_res_samples=save_high_res_samples,
            save_dir=save_dir,
            initial_delay=initial_delay,
        )
        self.make_pulse(grid, file, P_0)
        self.add_OPPM_noise(grid, noise_seed=quantum_noise_seed)
        self.get_ESD_and_PSD(grid, self.field)
        self.get_photon_spectrum(grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(grid, self.field)
        self._roll_along_time_axis(grid)

    def make_pulse(self, grid, file, P_0):
        raw_data = utils.interpolate_data_from_file(
            file, grid.time_window, 1, 1
        )
        tmp_pulse = np.zeros((grid.points, 2))
        max_raw_data = np.amax(raw_data)
        tmp_pulse[:, 0] = P_0[0] * raw_data / max_raw_data
        tmp_pulse[:, 1] = P_0[1] * raw_data / max_raw_data
        self.field = np.sqrt(tmp_pulse, dtype=np.complex128)
        self.field = self.field.T


class pulse_from_numpy_array(_pulse_base):
    def __init__(
        self,
        grid,
        pulse_array,
        P_0,
        repetition_rate,
        quantum_noise_seed=None,
        high_res_sampling=False,
        save_high_res_samples=False,
        save_dir=None,
        initial_delay=0,
    ):
        super().__init__(
            grid,
            repetition_rate,
            high_res_sampling=high_res_sampling,
            save_high_res_samples=save_high_res_samples,
            save_dir=save_dir,
            initial_delay=initial_delay,
        )
        self.make_pulse(grid, pulse_array, P_0)
        self.add_OPPM_noise(grid, noise_seed=quantum_noise_seed)
        self.get_ESD_and_PSD(grid, self.field)
        self.get_photon_spectrum(grid, self.field)
        self.get_transform_limit(self.field)
        self.get_energy_and_average_power(grid, self.field)
        self._roll_along_time_axis(grid)

    def make_pulse(self, grid, pulse_array, P_0):
        tmp_pulse = np.zeros((grid.points, 2))
        max_pulse_array = np.amax(pulse_array)
        tmp_pulse[:, 0] = P_0[0] * pulse_array / max_pulse_array
        tmp_pulse[:, 1] = P_0[1] * pulse_array / max_pulse_array
        self.field = np.sqrt(tmp_pulse, dtype=np.complex128)
        self.field = self.field.T


__all__ = [
    "complex_first_order_degree_of_coherence",
    "pulse",
    "pulse_from_measured_PSD",
    "pulse_from_text_data",
    "pulse_from_numpy_array",
]
