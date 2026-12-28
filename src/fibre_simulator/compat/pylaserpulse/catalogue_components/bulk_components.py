"""Faithful parametric bulk components from pyLaserPulse's GPL catalogue."""

from __future__ import annotations

import numpy as np

from .. import data_paths as paths
from .. import base_components as bc
from .. import utils


class half_wave_plate(bc.component):
    """Zero-order half-wave plate with the catalogue's fixed parameters."""

    def __init__(self, grid, lambda_c, angle):
        loss = 0.01
        trans_bw = 150e-9
        epsilon = -1
        beamsplitting = 0
        crosstalk = 0
        super().__init__(
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            grid,
            crosstalk,
            output_coupler=False,
        )


class quarter_wave_plate(bc.component):
    """Zero-order quarter-wave plate with the catalogue's fixed parameters."""

    def __init__(self, grid, lambda_c, angle):
        loss = 0.01
        trans_bw = 150e-9
        epsilon = 0 + 1j
        beamsplitting = 0
        crosstalk = 0
        super().__init__(
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            grid,
            crosstalk,
            output_coupler=False,
        )


class Thorlabs_broadband_PBS(bc.component):
    """Broadband PBS using the historical approximate catalogue values."""

    def __init__(self, grid, lambda_c, output_coupler):
        loss = 0.075
        trans_bw = 150e-9
        epsilon = 2e-3
        angle = 0
        beamsplitting = 1
        crosstalk = 1e-3
        super().__init__(
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            grid,
            crosstalk,
            output_coupler=output_coupler,
            coupler_type="polarization",
        )


class Thorlabs_Laserline_bandpass(bc.component):
    """Laserline bandpass using the historical approximate catalogue values."""

    def __init__(self, grid, transmission_bandwidth, lambda_c):
        loss = 0.25
        epsilon = 1
        angle = 0
        beamsplitting = 0
        crosstalk = 1e-3
        super().__init__(
            loss,
            transmission_bandwidth,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            grid,
            crosstalk,
            output_coupler=False,
        )


class Andover_155FS10_25_bandpass(bc.component):
    """Bandpass whose measured profile is read from a caller-supplied file.

    The path comes from ``data_paths``; no product data is distributed here.
    """

    def __init__(self, grid, peak_transmission=0.324244):
        loss = 0
        epsilon = 1
        angle = 0
        beamsplitting = 0
        crosstalk = 1e-3
        trans_bw = 1e-9
        super().__init__(
            loss,
            trans_bw,
            grid.lambda_c,
            epsilon,
            angle,
            beamsplitting,
            grid,
            crosstalk,
            output_coupler=False,
        )
        loss_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Andover_155FS10_25_bandpass,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        loss_data[loss_data < 0] = 0
        loss_data = peak_transmission * loss_data / np.amax(loss_data)
        self.transmission_spectrum = utils.fftshift(loss_data)


class AA_Optoelectronic_AOM_MT200_A02_980_1100(bc.pulse_picker):
    """AA Optoelectronic 200 MHz AOM with its native rise-time guard."""

    def __init__(self, grid, time_open, rate_reduction_factor, input_rep_rate):
        if time_open >= 20e-9:
            loss = 1 - (0.98 * 0.8)
            lambda_c = 1040e-9
            trans_bw = 120e-9
            epsilon = 1
            super().__init__(
                loss,
                trans_bw,
                lambda_c,
                epsilon,
                0,
                0,
                grid,
                1e-5,
                time_open,
                rate_reduction_factor,
                input_rep_rate,
                order=10,
            )
        else:
            raise ValueError(
                "The AA Optoelectronic MT200-A0.2-xx 200 MHz AOM has a "
                "specified rise time of 10 ns. Parameter time_open cannot be "
                "less than 20 ns."
            )


__all__ = [
    "AA_Optoelectronic_AOM_MT200_A02_980_1100",
    "Thorlabs_Laserline_bandpass",
    "Thorlabs_broadband_PBS",
    "half_wave_plate",
    "quarter_wave_plate",
]
