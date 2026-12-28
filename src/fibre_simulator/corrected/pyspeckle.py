"""Correction of pyspeckle 0.6.1, applied over the faithful port ``compat.pyspeckle``."""

import numpy as np

from . import Corrections
from ..compat.pyspeckle import generators

corrections = c = Corrections("pyspeckle")
c.declare("polarisation-mix", "divides each of the two patterns by its own maximum before the sum, so that the degree of polarisation is not the one asked")


@c.replace("polarisation-mix", (generators, "_speckle_from_mask"))
def _(original):
    def _speckle_from_mask(mask, dims, polarization=1):
        def pattern():  # same random numbers as the original
            field = np.fft.fftshift(np.fft.fftn(np.exp(2j * np.pi * np.random.rand(*mask.shape)) * mask))
            return abs(field[tuple(slice(None, n) for n in dims)]) ** 2

        if polarization >= 1:
            return original(mask, dims, polarization)
        y = 0.5 * (1 + polarization) * pattern() + 0.5 * (1 - polarization) * pattern()  # corrected: one common scale
        return y / (np.max(y) or 1)

    return _speckle_from_mask
