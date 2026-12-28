"""Fourier conventions of the pinned ``laserfun`` snapshot.

Source mapping
--------------
``time_to_frequency`` reproduces ``laserfun.pulse.FFT`` and
``frequency_to_time`` reproduces ``laserfun.pulse.IFFT`` from the source
manifest.  The apparently reversed FFT direction is intentional and belongs
to the compatibility contract.
"""

from __future__ import annotations

import numpy as np
from scipy import fftpack


def time_to_frequency(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Transform a centred time-domain array to the native spectral layout."""

    complex_values = values.astype("complex128")
    shifted_time = fftpack.fftshift(complex_values, axes=(axis,))
    transformed = fftpack.ifft(shifted_time, axis=axis)
    return fftpack.ifftshift(transformed, axes=(axis,))


def frequency_to_time(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Transform a native spectral array back to centred time-domain values."""

    complex_values = values.astype("complex128")
    shifted_frequency = fftpack.fftshift(complex_values, axes=(axis,))
    transformed = fftpack.fft(shifted_frequency, axis=axis)
    return fftpack.ifftshift(transformed, axes=(axis,))

