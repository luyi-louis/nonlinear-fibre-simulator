"""Pulse behaviour of the pinned ``laserfun`` snapshot.

This module intentionally retains source-specific units and numerical choices:
picoseconds, terahertz, nanometres, fields in ``sqrt(W)`` and the native global
random state. Numerical spectrograms and their historical plotting wrapper are
admitted.
"""

from __future__ import annotations

import numpy as np
import scipy
import matplotlib.pyplot as plt

from .transforms import frequency_to_time, time_to_frequency


if hasattr(np, "trapezoid"):
    _trapezoid = np.trapezoid
else:
    _trapezoid = np.trapz


C_M_PER_S = 299_792_458.0
C_NM_PER_PS = C_M_PER_S * 1e9 / 1e12


class Pulse:
    """Compatibility representation of a single ``laserfun`` pulse.

    Only behaviour admitted by the first contract is exposed.  Names mirror the
    source while this port is being verified; a common API will be designed
    only after comparison with other engines.
    """

    def __init__(
        self,
        pulse_type: str = "sech",
        center_wavelength_nm: float = 1550,
        fwhm_ps: float = 0.2,
        time_window_ps: float = 10.0,
        power: float = 1.0,
        epp: float | None = None,
        npts: int = 2**12,
        power_is_avg: bool = False,
        frep_MHz: float = 100,
        GDD: float = 0.0,
        TOD: float = 0.0,
        FOD: float = 0.0,
    ) -> None:
        self.npts = npts
        self.center_wavelength_nm = center_wavelength_nm
        self.time_window_ps = time_window_ps

        if pulse_type == "sech":
            width_factor = 2 * np.arccosh(np.sqrt(2))
            self.at = np.sqrt(power) / np.cosh(
                self.t_ps / (fwhm_ps / width_factor)
            )
        elif pulse_type == "gaussian":
            self.at = np.sqrt(power) * np.exp(
                -2 * np.log(2) * self.t_ps**2 / fwhm_ps**2
            )
        elif pulse_type == "sinc":
            width_factor = 2.78311475647
            natural_width_ps = fwhm_ps / width_factor
            self.at = np.sqrt(power) * np.sinc(
                self.t_ps / (natural_width_ps * np.pi)
            )
        else:
            raise ValueError("Pulse type not recognized.")

        if power_is_avg:
            self.at = self.at * np.sqrt(power / (frep_MHz * 1.0e6 * self.epp))

        if epp is not None:
            self.epp = epp

        self.chirp_pulse_W(GDD, TOD, FOD)

    @property
    def npts(self) -> int:
        return self._npts

    @npts.setter
    def npts(self, value: int) -> None:
        self._npts = int(value)

    @property
    def centerfrequency_THz(self) -> float:
        return self._centerfrequency_THz

    @centerfrequency_THz.setter
    def centerfrequency_THz(self, value: float) -> None:
        assert value > 1.0
        self._centerfrequency_THz = value

    @property
    def time_window_ps(self) -> float:
        return self._time_window_ps

    @time_window_ps.setter
    def time_window_ps(self, value: float) -> None:
        self._time_window_ps = value

    @property
    def aw(self) -> np.ndarray:
        return self._aw

    @aw.setter
    def aw(self, value: np.ndarray) -> None:
        # The source recreates an npts-sized complex array on every assignment.
        self._aw = np.zeros((self._npts,), dtype=np.complex128)
        self._aw[:] = value

    @property
    def w0_THz(self) -> float:
        return 2.0 * np.pi * self._centerfrequency_THz

    @property
    def center_wavelength_nm(self) -> float:
        return C_NM_PER_PS / self._centerfrequency_THz

    @center_wavelength_nm.setter
    def center_wavelength_nm(self, wavelength_nm: float) -> None:
        self.centerfrequency_THz = C_NM_PER_PS / wavelength_nm

    @property
    def v_THz(self) -> np.ndarray:
        return (
            2.0
            * np.pi
            * np.arange(-self.npts / 2, self.npts / 2)
            / (self.npts * self.dt_ps)
        )

    @property
    def w_THz(self) -> np.ndarray:
        return self.v_THz + self.w0_THz

    @property
    def f_THz(self) -> np.ndarray:
        return (self.v_THz + self.w0_THz) / (2 * np.pi)

    @property
    def wavelength_nm(self) -> np.ndarray:
        return C_NM_PER_PS / self.f_THz

    @property
    def t_ps(self) -> np.ndarray:
        return np.linspace(
            -self._time_window_ps / 2.0,
            self._time_window_ps / 2.0,
            self._npts,
            endpoint=False,
        )

    @property
    def dt_ps(self) -> float:
        return self._time_window_ps / np.double(self._npts)

    @property
    def df_THz(self) -> float:
        frequencies = self.f_THz
        return frequencies[1] - frequencies[0]

    @property
    def at(self) -> np.ndarray:
        return frequency_to_time(self._aw.copy())

    @at.setter
    def at(self, value: np.ndarray) -> None:
        self.aw = time_to_frequency(value)

    @property
    def it(self) -> np.ndarray:
        return np.abs(self.at) ** 2

    @property
    def epp(self) -> float:
        return (self.dt_ps * 1e-12) * _trapezoid(np.abs(self.at) ** 2)

    @epp.setter
    def epp(self, desired_energy_joule: float) -> None:
        self.at = self.at * np.sqrt(desired_energy_joule / self.epp)

    def psd(self, units: str = "W", rep_rate=1) -> np.ndarray:
        """Return the native spectral-power conversion for ``self.aw``."""

        if rep_rate == 1:
            print("Note: the rep-rate is set to 1; per-pulse values returned.")

        # The source computes every branch before selecting the requested unit.
        f = self.f_THz
        df = (f[1] - f[0]) * 1e12
        J_Hz = np.abs(self.aw) ** 2
        J_per_bin = J_Hz / df
        mW_per_bin = J_per_bin * rep_rate * 1e3

        mW_per_THz = mW_per_bin / (df * 1e-12)
        dBm_per_THz = 10 * np.log10(mW_per_THz)

        wl_nm = C_NM_PER_PS / f
        wl_m = wl_nm * 1e-9
        nm_per_bin = wl_m**2 / 3e8 * df * 1e9
        mW_per_nm = mW_per_bin / nm_per_bin
        dBm_per_nm = 10 * np.log10(mW_per_nm)

        if units == "mW/bin":
            return mW_per_bin
        if units == "mW/THz":
            return mW_per_THz
        if units == "dBm/THz":
            return dBm_per_THz
        if units == "mW/nm":
            return mW_per_nm
        if units == "dBm/nm":
            return dBm_per_nm
        raise ValueError("Units not recognized.")

    def psd_wavelength(
        self, wl_min: float = 500, wl_max: float = 2500, wl_step: float = 0.2
    ) -> None:
        """Preserve the source stub, including its implicit ``None`` result."""

        del wl_min, wl_max, wl_step
        return None

    def clone_pulse(self, p: "Pulse") -> None:
        # The native argument name is part of the call: ``clone_pulse(p=other)``.
        self.npts = p.npts
        self.centerfrequency_THz = p.centerfrequency_THz
        self.time_window_ps = p.time_window_ps
        self.aw = p.aw

    def create_cloned_pulse(self) -> "Pulse":
        clone = Pulse()
        clone.clone_pulse(self)
        return clone

    def add_noise(self, noise_type: str = "sqrt_N_freq") -> None:
        size_of_bins = self.df_THz * 1e-12
        power_per_bin = np.abs(self.aw) ** 2 / size_of_bins

        h = 6.62607004e-34
        photon_energy = h * self.f_THz * 1e-12
        photons_per_bin = power_per_bin / photon_energy
        photons_per_bin[photons_per_bin < 0] = 0

        size = np.shape(self.aw)[0]
        random_intensity = np.random.normal(size=size)
        random_phase = np.random.uniform(size=size) * 2 * np.pi

        if noise_type == "sqrt_N_freq":
            noise = (
                random_intensity
                * np.sqrt(photons_per_bin)
                * photon_energy
                * size_of_bins
                * np.exp(1j * random_phase)
            )
        elif noise_type == "one_photon_freq":
            noise = (
                random_intensity
                * photon_energy
                * size_of_bins
                * np.exp(1j * random_phase)
            )
        else:
            raise ValueError("noise_type not recognized.")

        self.aw = self.aw + noise

    def chirp_pulse_W(
        self,
        GDD: float,
        TOD: float = 0,
        FOD: float = 0.0,
        w0_THz: float | None = None,
    ) -> None:
        if w0_THz is None:
            relative_frequency = self.v_THz
            phase = (
                1j * (GDD / 2.0) * relative_frequency**2
                + 1j * (TOD / 6.0) * relative_frequency**3
                + 1j * (FOD / 24.0) * relative_frequency**4
            )
            self.aw = np.exp(phase) * self.aw
            return

        relative_frequency = self.w_THz - w0_THz
        phase = (
            1j * (GDD / 2.0) * relative_frequency**2
            + 1j * (TOD / 6.0) * relative_frequency**3
            + 1j * (FOD / 24.0) * relative_frequency**4
        )
        # Kept as in the source: the source accesses ``self.AW`` here although
        # only ``self.aw`` exists.  Keep the same failing attribute access.
        self.aw = np.exp(phase) * self.AW  # type: ignore[attr-defined]

    def calc_width(self, level: float = 0.5) -> float:
        def crossing_positions(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            crossings = np.abs(np.diff(np.sign(y))).astype(bool)
            return x[:-1][crossings] + np.diff(x)[crossings] / (
                np.abs(y[1:][crossings] / y[:-1][crossings]) + 1
            )

        intensity = np.abs(self.at) ** 2
        intensity = intensity / np.max(intensity)
        roots = crossing_positions(self.t_ps, intensity - level)
        return np.max(roots) - np.min(roots)

    def transform_limit(self) -> "Pulse":
        result = self.create_cloned_pulse()
        result.aw = np.abs(result.aw)
        return result

    def plot_spectrogram(
        self,
        gate_type="xfrog",
        gate_function_width_ps=0.020,
        time_steps=500,
        wavelength_or_frequency="frequency",
        ylabels_of_interest=[],
    ):
        DELAYS, FREQS_OR_WLS, extent, spectrogram = self.spectrogram(
            gate_type=gate_type,
            gate_function_width_ps=gate_function_width_ps,
            time_steps=time_steps,
            wavelength_or_frequency=wavelength_or_frequency,
        )

        AT = self.at
        t_ps = self.t_ps

        fig, (ax0, ax1) = plt.subplots(
            2,
            1,
            figsize=(8, 8),
            gridspec_kw={"height_ratios": [1, 2]},
            sharex=True,
        )

        ax0.plot(t_ps, np.abs(AT), label="Pulse")
        ax0.set_xlabel("Time (ps)")
        ax0.set_ylabel("Amplitude (a.u.)")
        ax0.legend()

        im = ax1.imshow(
            np.abs(spectrogram),
            aspect="auto",
            extent=extent,
            origin="lower",
            cmap="viridis",
        )

        if wavelength_or_frequency == "frequency":
            ax1.set_ylabel("Frequency (THz)")

            for wl in ylabels_of_interest:
                ax1.axhline(
                    y=wl, color="white", linestyle="--", linewidth=1
                )
                ax1.text(
                    x=extent[1] - 0.6,
                    y=wl + 10,
                    s=f"{wl} THz",
                    color="white",
                    verticalalignment="center",
                )

        elif wavelength_or_frequency == "wavelength":
            ax1.set_ylabel("Wavelength (nm)")

            for wl in ylabels_of_interest:
                ax1.axhline(
                    y=wl, color="white", linestyle="--", linewidth=1
                )
                ax1.text(
                    x=extent[1] - 0.5,
                    y=wl + 60,
                    s=f"{wl} nm",
                    color="white",
                    verticalalignment="center",
                )

        else:
            raise ValueError(
                'wavelength_or_frequency must be either "wavelength" or '
                '"frequency"'
            )

        ax1.set_xlabel("Time (ps)")

        ax1.xaxis.set_tick_params(labelbottom=True)
        ax0.xaxis.set_tick_params(labelbottom=True)
        ax0.grid(True, which="both")

        plt.tight_layout()
        plt.show()
        return fig, (ax0, ax1)

    def spectrogram(
        self,
        gate_type="xfrog",
        gate_function_width_ps=0.020,
        time_steps=500,
        wavelength_or_frequency="frequency",
    ):
        def gauss(x, A=1, mu=0, sigma=1):
            return A * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2))

        t = self.t_ps

        delay = np.linspace(np.min(t), np.max(t), time_steps)
        D, T = np.meshgrid(delay, t)
        D, AT = np.meshgrid(delay, self.at)

        phase = np.unwrap(np.angle(AT))
        amp = np.abs(AT)

        if gate_type == "xfrog":
            gate_function = gauss(
                T, mu=D, sigma=gate_function_width_ps
            )
        elif gate_type == "frog":
            dstep = float(delay[1] - delay[0])
            tstep = float(t[1] - t[0])

            dcoord = D * 0
            tcoord = (T - D - np.min(T)) / tstep

            gate_function_real = (
                scipy.ndimage.interpolation.map_coordinates(
                    np.real(AT), (tcoord, dcoord)
                )
            )
            gate_function_imag = (
                scipy.ndimage.interpolation.map_coordinates(
                    np.imag(AT), (tcoord, dcoord)
                )
            )
            gate_function = gate_function_real + 1j * gate_function_imag
        else:
            raise ValueError(
                'Type ""%s"" not recognized. Type must be "xfrog" or "frog".'
                % gate_type
            )

        E = amp * gate_function * np.exp(1j * phase)

        spectrogram = np.fft.ifft(E, axis=0)
        spectrogram = np.fft.fftshift(spectrogram, axes=0)

        freqs = np.fft.fftfreq(np.shape(E)[0], t[1] - t[0])
        freqs = np.fft.fftshift(freqs)
        freqs = freqs + self.centerfrequency_THz

        DELAYS, FREQS = np.meshgrid(delay, freqs)

        if wavelength_or_frequency == "frequency":
            extent = (
                np.min(DELAYS),
                np.max(DELAYS),
                np.min(FREQS),
                np.max(FREQS),
            )
            return DELAYS, FREQS, extent, np.abs(spectrogram)

        elif wavelength_or_frequency == "wavelength":
            frequencies_THz = FREQS[:, 1]
            wl_min = self.center_wavelength_nm / 2.5
            wl_max = self.center_wavelength_nm * 2.5

            wavelength_grid = np.linspace(
                wl_min, wl_max, np.shape(FREQS)[0]
            )
            new_frequencies_grid = C_NM_PER_PS / wavelength_grid

            spectrogram_interpolated = np.zeros(
                (len(wavelength_grid), np.shape(spectrogram)[1])
            )

            for i in range(np.shape(spectrogram)[1]):
                spectrogram_interpolated[:, i] = np.interp(
                    new_frequencies_grid,
                    frequencies_THz,
                    np.abs(spectrogram[:, i]),
                )

            WAVELENGTHS, DELAYS = np.meshgrid(wavelength_grid, delay)
            extent = (
                np.min(DELAYS),
                np.max(DELAYS),
                np.min(wavelength_grid),
                np.max(wavelength_grid),
            )
            return DELAYS, WAVELENGTHS, extent, spectrogram_interpolated

        else:
            raise ValueError(
                'wavelength_or_frequency must be either "wavelength" or "frequency"'
            )

