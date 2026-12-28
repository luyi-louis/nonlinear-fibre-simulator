"""Explicit file boundary for data-dependent pyLaserPulse components.

The native ``pyLaserPulse.data.paths`` module builds absolute paths to files
shipped with the original package. This consolidated project ships none of
them: no path, curve or product value is stored here, and nothing is searched
for. A caller who owns a file assigns its path before construction, e.g.::

    data_paths.components.loss_spectra.Andover_155FS10_25_bandpass = path
    data_paths.materials.loss_spectra.silica = path
    data_paths.materials.Raman_profiles.silica = path
    data_paths.materials.Sellmeier_coefficients.silica = path
    data_paths.fibres.cross_sections.Yb_Al_silica = path

Reading a path that was never assigned raises ``AttributeError``.
"""

from __future__ import annotations

from types import SimpleNamespace


components = SimpleNamespace(loss_spectra=SimpleNamespace())
materials = SimpleNamespace(
    loss_spectra=SimpleNamespace(),
    Raman_profiles=SimpleNamespace(),
    Sellmeier_coefficients=SimpleNamespace(),
)
fibres = SimpleNamespace(cross_sections=SimpleNamespace())


__all__ = ["components"]
