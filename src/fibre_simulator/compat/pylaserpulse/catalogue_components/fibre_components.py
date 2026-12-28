"""Faithful branded fibre-coupled components from pyLaserPulse's GPL catalogue.

Measured transmission curves are read from the paths the caller has assigned in
``data_paths``; none is shipped.
"""

from __future__ import annotations

import numpy as np

from .. import base_components as bc
from .. import data_paths as paths
from .. import utils
from . import passive_fibres as pf


class JDSU_fused_976_1030_WDM(bc.fibre_component):
    """Fused WDM with a measured curve; its spectrum keeps a single row."""

    def __init__(
        self, grid, length_in, length_out, beat_length, verbose=False
    ):
        tol = 1e-5
        loss = 0
        trans_bw = np.inf
        epsilon = 1
        angle = 0
        beamsplitting = 0
        crosstalk = 1e-3
        input_fibre = pf.Corning_HI1060(grid, length_in, beat_length, tol)
        output_fibre = pf.Corning_HI1060(grid, length_out, beat_length, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            grid.lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            verbose=verbose,
        )

        wdm_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.fused_WDM_976_1030,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        wdm_data[wdm_data > 1] = 1
        wdm_data[wdm_data < 1e-3] = 1e-3
        self.component.transmission_spectrum = utils.fftshift(wdm_data)


class Thorlabs_IO_J_1030(bc.fibre_component):
    """Thorlabs 1030 nm isolator; its spectrum keeps a single row."""

    def __init__(self, grid, length_in, length_out, verbose=False):
        tol = 1e-5
        loss = 0
        trans_bw = np.inf
        epsilon = 0.126
        angle = 0
        beamsplitting = 0
        crosstalk = 0.03
        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            grid.lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            verbose=verbose,
        )
        iso_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Thorlabs_IO_J_1030,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        iso_data[iso_data > 1] = 1
        iso_data[iso_data < 0] = 0
        self.component.transmission_spectrum = utils.fftshift(iso_data)


class Opneti_1x2_PM_filter_coupler_500mW(bc.fibre_component):
    """Opneti 1x2 PM filter coupler, 500 mW."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        lambda_c,
        split_fraction,
        output_coupler=True,
        verbose=False,
    ):
        tol = 1e-5
        loss = 0.17
        trans_bw = 40e-9
        epsilon = 1
        angle = 0
        crosstalk = 0.01
        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)

        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            split_fraction,
            crosstalk,
            order=5,
            output_coupler=output_coupler,
            verbose=verbose,
        )


class Opneti_1x2_PM_95_5_filter_coupler_500mW_fast_axis_blocked(
    bc.fibre_component
):
    """Opneti 95/5 PM tap with a measured curve and a blocked fast axis."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        lambda_c,
        output_coupler=True,
        verbose=False,
    ):
        tol = 1e-5
        loss = 0.17
        trans_bw = 40e-9
        epsilon = 0.08
        angle = 0
        crosstalk = 0.0
        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        split_fraction = 0.9445

        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            split_fraction,
            crosstalk,
            order=5,
            output_coupler=output_coupler,
            verbose=verbose,
        )

        tap_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Opneti_95_5_PM_fibre_tap_fast_axis_blocked,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        tap_data[tap_data > 1] = 1
        tap_data[tap_data < 1e-6] = 1e-6
        self.component.transmission_spectrum = utils.fftshift(tap_data)
        self.component.transmission_spectrum = (
            self.component.transmission_spectrum[None, :].repeat(2, axis=0)
        )


class Opneti_PM_isolator_WDM_hybrid(bc.fibre_component):
    """Opneti PM isolator and WDM hybrid."""

    def __init__(self, grid, length_in, length_out, lambda_c, verbose=False):
        tol = 1e-5
        loss = 0.52
        trans_bw = 40e-9
        epsilon = 0.126
        angle = 0
        beamsplitting = 0
        crosstalk = 0.001

        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            order=5,
            verbose=verbose,
        )


class Opneti_high_power_PM_isolator(bc.fibre_component):
    """Opneti high-power PM isolator with a measured curve."""

    def __init__(self, grid, length_in, length_out, lambda_c, verbose=False):
        tol = 1e-5
        loss = 0.2
        trans_bw = 150e-9
        epsilon = 0.056
        angle = 0
        beamsplitting = 0
        crosstalk = 0.01

        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            order=5,
            verbose=verbose,
        )

        iso_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Opneti_high_power_isolator_HPMIS_1030_1_250_5,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        iso_data[iso_data > 1] = 1
        iso_data[iso_data < 1e-6] = 1e-6
        self.component.transmission_spectrum = utils.fftshift(iso_data)
        self.component.transmission_spectrum = (
            self.component.transmission_spectrum[None, :].repeat(2, axis=0)
        )


class Opneti_high_power_filter_WDM_1020_1080(bc.fibre_component):
    """Opneti high-power filter WDM with a measured curve."""

    def __init__(self, grid, length_in, length_out, verbose=False):
        tol = 1e-5
        loss = 0
        trans_bw = np.inf
        epsilon = 1
        angle = 0
        beamsplitting = 0
        crosstalk = 0.01

        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            grid.lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            order=5,
            verbose=verbose,
        )

        wdm_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Opneti_microoptic_976_1030_wdm,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
            fill_value=(1.3e-03, 5.946e-01),
        )
        wdm_data[wdm_data > 1] = 1
        wdm_data[wdm_data < 1e-6] = 1e-6
        self.component.transmission_spectrum = utils.fftshift(wdm_data)
        self.component.transmission_spectrum = (
            self.component.transmission_spectrum[None, :].repeat(2, axis=0)
        )


class AFR_fast_axis_blocking_isolator_PMI_03_1_P_N_B_F(bc.fibre_component):
    """AFR low-power fast-axis blocking isolator."""

    def __init__(self, grid, length_in, length_out, lambda_c, verbose=False):
        tol = 1e-5
        loss = 0.5
        trans_bw = 20e-9
        epsilon = 0.051
        angle = 0
        beamsplitting = 0
        crosstalk = 0.01

        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            order=5,
            verbose=verbose,
        )


class Opneti_fast_axis_blocking_isolator_PMIS_S_P_1030(bc.fibre_component):
    """Opneti low-power fast-axis blocking isolator with a measured curve."""

    def __init__(self, grid, length_in, length_out, lambda_c, verbose=False):
        tol = 1e-5
        loss = 0.5
        trans_bw = 20e-9
        epsilon = 0.051
        angle = 0
        beamsplitting = 0
        crosstalk = 0.01

        input_fibre = pf.PM980_XP(grid, length_in, tol)
        output_fibre = pf.PM980_XP(grid, length_out, tol)
        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            beamsplitting,
            crosstalk,
            order=5,
            verbose=verbose,
        )

        iso_data = utils.interpolate_data_from_file(
            paths.components.loss_spectra.Opneti_microoptic_isolator_PMIS_S_P_1030_F,
            grid.lambda_window,
            1e-9,
            1,
            interp_kind="linear",
        )
        iso_data[iso_data > 1] = 1
        iso_data[iso_data < 1e-6] = 1e-6
        self.component.transmission_spectrum = utils.fftshift(iso_data)
        self.component.transmission_spectrum = (
            self.component.transmission_spectrum[None, :].repeat(2, axis=0)
        )


class Gooch_and_Housego_FiberQ_PM_1060_200MHz(bc.fibre_pulse_picker):
    """Gooch & Housego Fiber-Q PM 1060 nm 200 MHz modulator."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        time_open,
        rate_reduction_factor,
        input_rep_rate,
    ):
        if time_open >= 20e-9:
            tol = 1e-5
            input_fibre = pf.PM980_XP(grid, length_in, tol)
            output_fibre = pf.PM980_XP(grid, length_out, tol)
            loss = 1 - 10 ** (-0.35)
            lambda_c = 1060e-9
            trans_bw = 60e-9
            epsilon = 0.1
            super().__init__(
                grid,
                input_fibre,
                output_fibre,
                loss,
                trans_bw,
                lambda_c,
                epsilon,
                0,
                0,
                1e-5,
                time_open,
                rate_reduction_factor,
                input_rep_rate,
                order=5,
            )
        else:
            raise ValueError(
                "The G&H FiberQ PM 1060 200 MHz AOM has a specified rise time "
                "of 10 ns. Parameter time_open cannot be less than 20 ns."
            )


class Aerodiode_fiber_coupled_100MHz_AOM_1064(bc.fibre_pulse_picker):
    """Aerodiode 1064AOM-1."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        time_open,
        rate_reduction_factor,
        input_rep_rate,
    ):
        if time_open >= 90e-9:
            tol = 1e-5
            input_fibre = pf.PM980_XP(grid, length_in, tol)
            output_fibre = pf.PM980_XP(grid, length_out, tol)
            loss = 1 - 10 ** (-0.12)
            lambda_c = 1045e-9
            trans_bw = 90e-9
            epsilon = 0.1
            super().__init__(
                grid,
                input_fibre,
                output_fibre,
                loss,
                trans_bw,
                lambda_c,
                epsilon,
                0,
                0,
                1e-5,
                time_open,
                rate_reduction_factor,
                input_rep_rate,
                order=10,
            )
        else:
            raise ValueError(
                "The Aerodiode 1064AOM-1 100 MHz AOM has a specified rise time "
                "of 45 ns. Parameter time_open cannot be less than 90 ns."
            )


class Aerodiode_fiber_coupled_200MHz_AOM_1064(bc.fibre_pulse_picker):
    """Aerodiode 1064AOM-2."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        time_open,
        rate_reduction_factor,
        input_rep_rate,
    ):
        if time_open >= 20e-9:
            tol = 1e-5
            input_fibre = pf.PM980_XP(grid, length_in, tol)
            output_fibre = pf.PM980_XP(grid, length_out, tol)
            loss = 1 - 10 ** (-0.25)
            lambda_c = 1045e-9
            trans_bw = 90e-9
            epsilon = 0.1
            super().__init__(
                grid,
                input_fibre,
                output_fibre,
                loss,
                trans_bw,
                lambda_c,
                epsilon,
                0,
                0,
                1e-5,
                time_open,
                rate_reduction_factor,
                input_rep_rate,
                order=10,
            )
        else:
            # The source names the 100 MHz model in this text.
            raise ValueError(
                "The Aerodiode 1064AOM-1 200 MHz AOM has a specified rise time "
                "of 10 ns. Parameter time_open cannot be less than 20 ns."
            )


class DKPhotonics_P_WDM_iso_tap_980_1550(bc.fibre_component):
    """DK Photonics PM WDM, isolator and tap for 980/1550 nm."""

    def __init__(
        self,
        grid,
        length_in,
        length_out,
        split_fraction,
        output_coupler=True,
        verbose=False,
    ):
        tol = 1e-5
        loss = 0.26
        lambda_c = 1547e-9
        trans_bw = 100e-9
        epsilon = 0.1
        angle = 0
        crosstalk = 0.0
        input_fibre = pf.PM1550_XP(grid, length_in, tol)
        output_fibre = pf.PM1550_XP(grid, length_out, tol)

        super().__init__(
            grid,
            input_fibre,
            output_fibre,
            loss,
            trans_bw,
            lambda_c,
            epsilon,
            angle,
            split_fraction,
            crosstalk,
            order=5,
            coupler_type="beamsplitter",
            output_coupler=output_coupler,
            verbose=verbose,
        )


__all__ = [
    "AFR_fast_axis_blocking_isolator_PMI_03_1_P_N_B_F",
    "Aerodiode_fiber_coupled_100MHz_AOM_1064",
    "Aerodiode_fiber_coupled_200MHz_AOM_1064",
    "DKPhotonics_P_WDM_iso_tap_980_1550",
    "Gooch_and_Housego_FiberQ_PM_1060_200MHz",
    "JDSU_fused_976_1030_WDM",
    "Opneti_1x2_PM_95_5_filter_coupler_500mW_fast_axis_blocked",
    "Opneti_1x2_PM_filter_coupler_500mW",
    "Opneti_PM_isolator_WDM_hybrid",
    "Opneti_fast_axis_blocking_isolator_PMIS_S_P_1030",
    "Opneti_high_power_PM_isolator",
    "Opneti_high_power_filter_WDM_1020_1080",
    "Thorlabs_IO_J_1030",
]
