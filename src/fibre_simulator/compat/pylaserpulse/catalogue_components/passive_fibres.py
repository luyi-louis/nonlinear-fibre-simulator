"""Faithful branded passive fibres from pyLaserPulse's GPL catalogue.

Each class only fixes the parameters of its ported parent. The silica files are
read from the paths the caller has assigned in ``data_paths``; none is shipped.
"""

from __future__ import annotations

from .. import base_components as bc
from .. import data_paths as paths


class Corning_HI1060(bc.step_index_passive_fibre):
    """Corning HI1060."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.19e-20, verbose=False
    ):
        core_diam = 5.3e-6
        NA = 0.14
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Corning_HI1060_FLEX(bc.step_index_passive_fibre):
    """Corning HI1060 FLEX, with the source's fitted numerical aperture."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.19e-20, verbose=False
    ):
        core_diam = 3.65e-6
        NA = 0.19096
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class SMF_28(bc.step_index_passive_fibre):
    """SMF-28."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.33e-20, verbose=False
    ):
        core_diam = 8.6e-6
        NA = 0.120354
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class SMF_28e(bc.step_index_passive_fibre):
    """SMF-28e, with the source's fitted numerical aperture."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.33e-20, verbose=False
    ):
        core_diam = 9e-6
        NA = 0.1209533
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class OFS_980(bc.step_index_passive_fibre):
    """OFS 980."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.33e-20, verbose=False
    ):
        core_diam = 4.3e-6
        NA = 0.1681453
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_SM2000D(bc.step_index_passive_fibre):
    """Nufern SM2000D, dispersion-shifted."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.33e-20, verbose=False
    ):
        core_diam = 2.1e-6
        NA = 0.369495227
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_FUD4258_UHNA(bc.step_index_passive_fibre):
    """Nufern FUD-4258, ultra-high numerical aperture."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.33e-20, verbose=False
    ):
        core_diam = 2.4e-6
        NA = 0.26
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_PLMA_GDF_10_125(bc.step_index_passive_fibre):
    """Nufern PLMA-GDF-10/125."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        core_diam = 11e-6
        NA = 0.08853
        fR = 0.18
        beat_length = 3.4e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_PLMA_GDF_10_125_M(bc.step_index_passive_fibre):
    """Nufern PLMA-GDF-10/125-M."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        core_diam = 11e-6
        NA = 0.075
        fR = 0.18
        beat_length = 3.4e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_PLMA_GDF_25_250(bc.step_index_passive_fibre):
    """Nufern PLMA-GDF-25/250-VIII; the source ignores the given ``tol``."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        core_diam = 25e-6
        NA = 0.065
        fR = 0.18
        tol = 1e-5
        beat_length = 4.12e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class SMF_780HP(bc.step_index_passive_fibre):
    """780HP."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.19e-20, verbose=False
    ):
        core_diam = 4.4e-6
        NA = 0.13
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class PM980_XP(bc.step_index_passive_fibre):
    """PM980-XP."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        core_diam = 5.5e-6
        NA = 0.12
        fR = 0.18
        beat_length = 2.7e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class PM1550_XP(bc.step_index_passive_fibre):
    """PM1550-XP."""

    def __init__(self, grid, length, tol, n2=2.33e-20, verbose=False):
        core_diam = 8.5e-6
        NA = 0.125
        fR = 0.18
        beat_length = 2.7e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class Nufern_PM_GDF_5_130(bc.step_index_passive_fibre):
    """Nufern PM-GDF-5/130."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        core_diam = 5.0e-6
        NA = 0.12
        fR = 0.18
        beat_length = 4.12e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class OFS_80414p2(bc.step_index_passive_fibre):
    """OFS 80414p2 highly nonlinear fibre; the source sets no birefringence."""

    def __init__(self, grid, length, tol, n2=3.4e-20, verbose=False):
        core_diam = 3.65e-6
        NA = 0.315
        fR = 0.18
        beat_length = 1e80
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class NKT_SC_5_1040(bc.photonic_crystal_passive_fibre):
    """NKT SC-5.0-1040."""

    def __init__(
        self, grid, length, beat_length, tol, n2=2.19e-20, verbose=False
    ):
        hole_pitch = 3.5e-6
        hole_diam_over_pitch = 0.585
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class NKT_SC_5_1040_PM(bc.photonic_crystal_passive_fibre):
    """NKT SC-5.0-1040-PM."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        hole_pitch = 3.5e-6
        hole_diam_over_pitch = 0.585
        fR = 0.18
        beat_length = 6e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class exail_IXF_SUP_5_125_1050_PM(bc.photonic_crystal_passive_fibre):
    """Exail IXF-SUP-5/125-1050-PM."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        hole_pitch = 3.76e-6
        hole_diam_over_pitch = 0.585
        fR = 0.18
        beat_length = 4.565e-3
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class NKT_NL_1050_NEG_1(bc.photonic_crystal_passive_fibre):
    """NKT NL-1050-NEG-1; ``tol`` comes before ``beat_length`` here."""

    def __init__(
        self, grid, length, tol, beat_length, n2=2.19e-20, verbose=False
    ):
        hole_pitch = 1.55e-6
        hole_diam_over_pitch = 0.37
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class NKT_femtowhite_800(bc.photonic_crystal_passive_fibre):
    """NKT femtoWHITE 800; ``tol`` comes before ``beat_length`` here."""

    def __init__(
        self, grid, length, tol, beat_length, n2=2.3e-20, verbose=False
    ):
        hole_pitch = 1.339e-6
        hole_diam_over_pitch = 0.635
        fR = 0.18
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )


class NKT_DC_200_40_PZ_SI(bc.photonic_crystal_passive_fibre):
    """NKT DC-200/40-PZ-SI, a declared approximation of the source."""

    def __init__(self, grid, length, tol, n2=2.19e-20, verbose=False):
        fR = 0.18
        hole_pitch = 10e-6
        hole_diam = 2.44e-6
        hole_diam_over_pitch = hole_diam / hole_pitch
        core_diam = 0.5 * 40e-6
        core_radius = core_diam / 2
        beat_length = 1e-2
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
            paths.materials.Sellmeier_coefficients.silica,
            verbose=verbose,
        )

        # The core is replaced only now: V, the index and the dispersion keep
        # the first geometry, as in the source.
        self.core_diam = core_diam
        self.core_radius = core_radius
        self.get_GNLSE_and_birefringence_parameters()


__all__ = [
    "Corning_HI1060",
    "Corning_HI1060_FLEX",
    "NKT_DC_200_40_PZ_SI",
    "NKT_NL_1050_NEG_1",
    "NKT_SC_5_1040",
    "NKT_SC_5_1040_PM",
    "NKT_femtowhite_800",
    "Nufern_FUD4258_UHNA",
    "Nufern_PLMA_GDF_10_125",
    "Nufern_PLMA_GDF_10_125_M",
    "Nufern_PLMA_GDF_25_250",
    "Nufern_PM_GDF_5_130",
    "Nufern_SM2000D",
    "OFS_80414p2",
    "OFS_980",
    "PM1550_XP",
    "PM980_XP",
    "SMF_28",
    "SMF_28e",
    "SMF_780HP",
    "exail_IXF_SUP_5_125_1050_PM",
]
