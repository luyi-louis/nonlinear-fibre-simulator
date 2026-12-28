"""Faithful GPL-3.0-or-later pyLaserPulse coupling classes."""

from __future__ import annotations

import numpy as np

from . import abstract_bases as bases
from . import utils


class fibreToFibreCoupling(bases.coupling_transmission_base):
    """Transmission loss between two spliced fibres."""

    def __init__(self, grid, comp1, comp2, name_list_1, name_list_2):
        super().__init__(grid)
        try:
            self._make_transmission_spectrum(
                comp1.effective_MFD, comp2.effective_MFD
            )
        except AttributeError:
            types = ("fibre_component", "fibre_pulse_picker")
            c1 = any(
                comp in name for name in name_list_1 for comp in types
            )
            c2 = any(
                comp in name for name in name_list_2 for comp in types
            )
            if c1 and c2:
                self._make_transmission_spectrum(
                    comp1.output_fibre.effective_MFD,
                    comp2.input_fibre.effective_MFD,
                )
            elif c1:
                self._make_transmission_spectrum(
                    comp1.output_fibre.effective_MFD,
                    comp2.effective_MFD,
                )
            elif c2:
                self._make_transmission_spectrum(
                    comp1.effective_MFD,
                    comp2.input_fibre.effective_MFD,
                )

    def _make_transmission_spectrum(self, MFD_1, MFD_2):
        d = 0.5 * (MFD_1 + MFD_2) / 12
        numerator = 2 * MFD_1 * MFD_2
        denominator = MFD_1**2 + MFD_2**2
        self.transmission_spectrum = (
            (numerator / denominator) ** 2
            * np.exp(-2 * d**2 / denominator)
        )
        self.transmission_spectrum = utils.fftshift(
            self.transmission_spectrum
        )


class freeSpaceToFibreCoupling(bases.coupling_transmission_base):
    """Transmission loss between free space and a fibre component."""

    def __init__(self, grid, comp):
        super().__init__(grid)
        self._make_transmission_spectrum(1.0003, comp.signal_ref_index)

    def _make_transmission_spectrum(self, ref_index_1, ref_index_2):
        numerator = ref_index_1 - ref_index_2
        denominator = ref_index_1 + ref_index_2
        self.transmission_spectrum = 1 - (numerator / denominator) ** 2
        self.transmission_spectrum = utils.fftshift(
            self.transmission_spectrum
        )


__all__ = ["fibreToFibreCoupling", "freeSpaceToFibreCoupling"]
