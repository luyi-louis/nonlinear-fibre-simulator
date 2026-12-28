"""Faithful branded doped fibres from pyLaserPulse's GPL catalogue.

Silica and cross-section files are read from the paths the caller has assigned
in ``data_paths``; none is shipped. The source has no thulium fibre.
"""

from __future__ import annotations

from .. import base_components as bc
from .. import data_paths as paths


class nLight_Yb1200_4_125(bc.step_index_active_fibre):
    """nLight (Liekki) Yb1200-4/125."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 4e-6
        NA = 0.12
        fR = 0.18
        tol = 1e-5
        doping_concentration = 9.15e25
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            cladding_pumping=False,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class ORC_HD406_YDF(bc.step_index_active_fibre):
    """ORC HD406; the caller gives the ion density."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        doping_concentration,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 5.3e-6
        NA = 0.14
        fR = 0.18
        tol = 1e-5
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class CorActive_SCF_YB550_4_125_19(bc.step_index_active_fibre):
    """CorActive SCF-YB550-4/125-19."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 4e-6
        NA = 0.19
        fR = 0.18
        tol = 1e-5
        doping_concentration = 1.45e26
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class OFS_R37003(bc.step_index_active_fibre):
    """OFS R37003, erbium."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 2.9e-6
        NA = 0.2963
        fR = 0.18
        tol = 1e-5
        doping_concentration = 4.75e24
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class OFS_EDF07_PM(bc.step_index_active_fibre):
    """OFS EDF07-PM; the operator uses Taylor coefficients of the source."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 4.5e-6
        NA = 0.21
        fR = 0.18
        tol = 1e-5
        beat_length = 5.2e-3
        doping_concentration = 3.85e24
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )

        Taylors = [
            3.57136311e-026,
            6.58171065e-041,
            -1.80618683e-055,
            2.44585290e-070,
            -1.27178335e-085,
            1.02371874e-100,
            -8.15133802e-116,
            -3.11227103e-129,
            -1.50932274e-144,
            3.33607789e-158,
        ]
        self.override_dispersion_using_Taylor_coefficients(Taylors)


class OFS_EDF08_PM(bc.step_index_active_fibre):
    """OFS EDF08-PM; the operator uses Taylor coefficients of the source."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 4.5e-6
        NA = 0.21
        fR = 0.18
        tol = 1e-5
        beat_length = 5.2e-3
        doping_concentration = 3.85e24
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )

        Taylors = [
            2.04472032e-026,
            1.04793944e-040,
            -2.25364515e-055,
            4.43083159e-070,
            -6.99350240e-084,
            -3.64616938e-098,
            1.10330252e-110,
            3.92135618e-125,
            -5.82910283e-138,
            -1.21900693e-152,
        ]
        self.override_dispersion_using_Taylor_coefficients(Taylors)


class nLight_Er80_4_125_HD_PM(bc.step_index_active_fibre):
    """nLight Er80-4/125-HD-PM."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 3.45e-6
        NA = 0.22
        fR = 0.18
        tol = 1e-5
        beat_length = 1.5e-2
        doping_concentration = 6e25
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class Thorlabs_Liekki_M5_980_125(bc.step_index_active_fibre):
    """Thorlabs/Liekki M-5(980/125), erbium."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 6e-6
        NA = 0.2247
        fR = 0.18
        tol = 1e-5
        doping_concentration = 3.5e24
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class NKT_DC_200_40_PZ_YB(bc.photonic_crystal_active_fibre):
    """NKT DC-200/40-PZ-YB, a declared approximation; cladding pump by default."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=True,
        n2=2.19e-20,
        verbose=False,
    ):
        fR = 0.18
        tol = 1e-5
        hole_pitch = 10e-6
        hole_diam = 2.44e-6
        hole_diam_over_pitch = hole_diam / hole_pitch
        core_diam = 0.5 * 40e-6
        doping_concentration = 1.5e25
        beat_length = 1e-2

        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 200e-6,
                "pump_delta_n": 1.45 - 1.325,
                "pump_cladding_n": 1.325,
            }
        else:
            self.cladding_pumping = {}

        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            hole_pitch,
            hole_diam_over_pitch,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            core_diam=core_diam,
            lifetime=1e-3,
            cladding_pumping=self.cladding_pumping,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )

        # The source then widens the core for the pump overlap only: the signal
        # quantities keep the 20 um core.
        if cladding_pumping:
            self.core_diam = 40e-6
            self.core_radius = self.core_diam / 2
            (
                self.pump_overlaps,
                self.pump_mode_area,
            ) = self._get_cladding_light_overlap_and_effective_area(
                self.pump.lambda_c, self.pump.points
            )


class Nufern_EDFC_980_HP(bc.step_index_active_fibre):
    """Nufern EDFC-980-HP, erbium."""

    def __init__(
        self,
        grid,
        length,
        beat_length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.33e-20,
        verbose=False,
    ):
        core_diam = 3.2e-6
        NA = 0.22968
        fR = 0.18
        tol = 1e-5
        doping_concentration = 4.6e24
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Er_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class Nufern_PLMA_YDF_10_125_M(bc.step_index_active_fibre):
    """Nufern PLMA-YDF-10/125-M, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 11e-6
        NA = 0.075
        fR = 0.18
        tol = 1e-5
        beat_length = 3.4e-3
        doping_concentration = 5.2e25
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 125e-6,
                "pump_delta_n": 1.4467 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


class Nufern_PM_YDF_5_130_VIII(bc.step_index_active_fibre):
    """Nufern PM-YDF-5/130-VIII, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 5e-6
        NA = 0.12
        fR = 0.18
        tol = 1e-5
        beat_length = 4.12e-3
        doping_concentration = 9.75e25
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 130e-6,
                "pump_delta_n": 1.45 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


class Nufern_PLMA_YDF_25_250(bc.step_index_active_fibre):
    """Nufern PLMA-YDF-25/250-VIII, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 25e-6
        NA = 0.065
        fR = 0.18
        tol = 1e-5
        beat_length = 4.12e-3
        doping_concentration = 2.975e25
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 250e-6,
                "pump_delta_n": 1.45 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


class Nufern_PLMA_30_400(bc.step_index_active_fibre):
    """Nufern PLMA-YDF-30/400-VIII, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 30e-6
        NA = 0.06
        fR = 0.18
        tol = 1e-5
        beat_length = 3.467e-3
        doping_concentration = 2.1e25
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 400e-6,
                "pump_delta_n": 1.45 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


class Nufern_FUD_4288_LMA_YDF_48_400E(bc.step_index_active_fibre):
    """Nufern FUD-4288 LMA-YDF-48/400E, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 48e-6
        NA = 0.05
        fR = 0.18
        tol = 1e-5
        beat_length = 0.1
        doping_concentration = 2.125e25
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 400e-6,
                "pump_delta_n": 1.45 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


class Nufern_PM_YSF_HI_HP(bc.step_index_active_fibre):
    """Nufern PM-YSF-HI-HP, with its own cross-section file."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 6e-6
        NA = 0.11
        fR = 0.18
        tol = 1e-5
        beat_length = 2.7e-3
        doping_concentration = 3.586e25
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Nufern_PM_YSF_HI_HP,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=0.945e-3,
            time_domain_gain=time_domain_gain,
            verbose=verbose,
        )


class Thorlabs_Liekki_Yb1200_6_125_DC(bc.step_index_active_fibre):
    """Liekki Yb1200-6/125DC, core or cladding pump."""

    def __init__(
        self,
        grid,
        length,
        seed_repetition_rate,
        pump_points,
        ASE_wl_lims,
        boundary_conditions,
        time_domain_gain=False,
        cladding_pumping=False,
        n2=2.19e-20,
        verbose=False,
    ):
        core_diam = 5e-6
        NA = 0.12
        fR = 0.18
        tol = 1e-5
        beat_length = 1e-2
        doping_concentration = 1.25e26
        if cladding_pumping:
            self.cladding_pumping = {
                "pump_core_diam": 125e-6,
                "pump_delta_n": 1.45 - 1.375,
                "pump_cladding_n": 1.375,
            }
        else:
            self.cladding_pumping = {}
        super().__init__(
            grid,
            length,
            paths.materials.loss_spectra.silica,
            paths.materials.Raman_profiles.silica,
            core_diam,
            NA,
            beat_length,
            n2,
            fR,
            tol,
            doping_concentration,
            paths.fibres.cross_sections.Yb_Al_silica,
            seed_repetition_rate,
            pump_points,
            ASE_wl_lims,
            paths.materials.Sellmeier_coefficients.silica,
            boundary_conditions,
            lifetime=1.5e-3,
            time_domain_gain=time_domain_gain,
            cladding_pumping=self.cladding_pumping,
            verbose=verbose,
        )


__all__ = [
    "CorActive_SCF_YB550_4_125_19",
    "NKT_DC_200_40_PZ_YB",
    "Nufern_EDFC_980_HP",
    "Nufern_FUD_4288_LMA_YDF_48_400E",
    "Nufern_PLMA_30_400",
    "Nufern_PLMA_YDF_10_125_M",
    "Nufern_PLMA_YDF_25_250",
    "Nufern_PM_YDF_5_130_VIII",
    "Nufern_PM_YSF_HI_HP",
    "OFS_EDF07_PM",
    "OFS_EDF08_PM",
    "OFS_R37003",
    "ORC_HD406_YDF",
    "Thorlabs_Liekki_M5_980_125",
    "Thorlabs_Liekki_Yb1200_6_125_DC",
    "nLight_Er80_4_125_HD_PM",
    "nLight_Yb1200_4_125",
]
