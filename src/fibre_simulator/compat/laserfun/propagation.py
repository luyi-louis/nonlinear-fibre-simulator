"""Propagation behaviour of the pinned :mod:`laserfun` snapshot.

The public names intentionally follow the source project while this layer is
being verified.  Numerical choices that look unusual--notably the FFT
directions, the inclusive frequency grid inside ``NLSE`` and the loss
conversion--are compatibility requirements, not corrections.

The admitted propagation contracts cover deterministic static fibres and
longitudinal ``GVD``/``D``/``n`` callbacks under LSODA, including the
historical Raman and self-steepening branches.  Other integrators remain
explicitly outside the verified profile.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import constants
from scipy.fftpack import fft, fftshift, ifft
from scipy.integrate import complex_ode
import scipy.ndimage

from .fiber import Fiber
from .pulse import C_M_PER_S, C_NM_PER_PS, Pulse


def dB(num):
    """Convert a field amplitude to decibels with the native convention."""

    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.abs(num) ** 2)


class PulseData:
    """Numerical propagation result for the admitted ``laserfun`` subset.

    The constructor and result conversions preserve source reference semantics:
    in particular, ``get_results('amplitude')`` returns the internal arrays.
    The historical four-panel plotting wrapper is also admitted.
    """

    def __init__(
        self,
        z: np.ndarray,
        AW: np.ndarray,
        AT: np.ndarray,
        pulse_in: Pulse,
        pulse_out: Pulse,
        fiber: Fiber,
    ) -> None:
        self.z = z
        self.AW = AW
        self.AT = AT
        self.pulse_in = pulse_in
        self.pulse_out = pulse_out
        self.fiber = fiber
        self.f_THz = pulse_out.f_THz
        self.t_ps = pulse_out.t_ps

    def get_results(
        self, data_type: str = "amplitude", rep_rate: float = 1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return results using the units and array semantics of the source."""

        if data_type == "amplitude":
            AW, AT = self.AW, self.AT
        elif data_type == "intensity":
            AW = np.abs(self.AW) ** 2
            AT = np.abs(self.AT) ** 2
        elif data_type == "dB":
            AW = dB(self.AW)
            AT = dB(self.AT)
        elif (
            data_type == "mW/bin"
            or data_type == "mW/THz"
            or data_type == "dBm/THz"
            or data_type == "mW/nm"
            or data_type == "dBm/nm"
        ):
            z = self.z
            f = self.pulse_in.f_THz
            df = (f[1] - f[0]) * 1e12

            J_Hz = np.abs(self.AW) ** 2
            J_per_bin = J_Hz / df
            mW_per_bin = J_per_bin * rep_rate * 1e3

            mW_per_THz = mW_per_bin / (df * 1e-12)
            dBm_per_THz = 10 * np.log10(mW_per_THz)

            wl_nm = C_NM_PER_PS / f
            wl_m = wl_nm * 1e-9
            nm_per_bin = wl_m**2 / C_M_PER_S * df * 1e9
            NM_PER_BIN, Z = np.meshgrid(nm_per_bin, z)
            mW_per_nm = mW_per_bin / NM_PER_BIN
            dBm_per_nm = 10 * np.log10(mW_per_nm)

            t = self.pulse_in.t_ps
            dt = (t[1] - t[0]) * 1e-12
            AT_J_per_bin = np.abs(self.AT) ** 2 * dt
            AT_mW_per_bin = AT_J_per_bin * rep_rate * 1e3
            AT_mW_per_ps = AT_mW_per_bin / (dt * 1e12)
            AT_dBm_per_ps = 10 * np.log10(AT_mW_per_ps)

            if data_type == "mW/bin":
                AW = mW_per_bin
                AT = AT_mW_per_bin
            elif data_type == "mW/THz":
                AW = mW_per_THz
                AT = AT_mW_per_ps
            elif data_type == "dBm/THz":
                AW = dBm_per_THz
                AT = AT_dBm_per_ps
            elif data_type == "mW/nm":
                AW = mW_per_nm
                AT = AT_mW_per_ps
            elif data_type == "dBm/nm":
                AW = dBm_per_nm
                AT = AT_dBm_per_ps
            else:
                raise ValueError("Units not recognized.")
        else:
            raise ValueError("data_type not recognized.")

        return self.z, self.f_THz, self.t_ps, AW, AT

    def get_results_wavelength(
        self,
        wmin=None,
        wmax=None,
        wn=None,
        data_type="intensity",
        rep_rate: float = 1,
    ):
        """Re-interpolate spectral results to the native wavelength grid."""

        z, f, t, AW, AT = self.get_results(
            data_type=data_type, rep_rate=rep_rate
        )
        c_nmps = constants.value("speed of light in vacuum") * 1e9 / 1e12

        if wmin is None:
            wmin = 0.25 * c_nmps / self.pulse_in.centerfrequency_THz
        if wmax is None:
            wmax = 4.0 * c_nmps / self.pulse_in.centerfrequency_THz
        if wn is None:
            wn = AW.shape[1] * 2

        new_wls = np.linspace(wmin, wmax, wn)
        NEW_WLS, NEW_Z = np.meshgrid(new_wls, z)
        NEW_F = c_nmps / NEW_WLS
        AW_WLS = scipy.ndimage.map_coordinates(
            AW,
            (
                (NEW_Z - np.min(z)) / (z[1] - z[0]),
                (NEW_F - np.min(f)) / (f[1] - f[0]),
            ),
            order=1,
            mode="nearest",
        )
        return z, new_wls, t, AW_WLS, AT

    def plot(
        self,
        flim: float | tuple[float, float] = 30,
        tlim: float | tuple[float, float] = 50,
        margin=0.2,
        wavelength=False,
        show=True,
        units="intensity",
        rep_rate=1e8,
    ):
        fig = plt.figure(figsize=(8, 8))
        ax0 = plt.subplot2grid((3, 2), (0, 0), rowspan=1)
        ax1 = plt.subplot2grid((3, 2), (0, 1), rowspan=1)
        ax2 = plt.subplot2grid(
            (3, 2), (1, 0), rowspan=2, sharex=ax0
        )
        ax3 = plt.subplot2grid(
            (3, 2), (1, 1), rowspan=2, sharex=ax1
        )

        z = self.z * 1e3

        if units == "amplitude":
            raise ValueError(
                "Cannot plot amplitude.", "Use intensity or other units."
            )
        elif units == "intensity":
            funits = "J * Hz"
            tunits = "J/sec"
        elif units == "mW/bin":
            funits = "mW/bin"
            tunits = "mW/bin"
        elif units == "mW/THz":
            funits = "mW/THz"
            tunits = "mW/sec"
        elif units == "dBm/THz":
            funits = "dBm/THz"
            tunits = "dBm/sec"
        elif units == "mW/nm":
            funits = "mW/nm"
            tunits = "mW/sec"
        elif units == "dBm/nm":
            funits = "dBm/nm"
            tunits = "dBm/sec"
        else:
            raise ValueError("Units not recognized.")

        if wavelength:
            ax0.set_xlabel("Wavelength (nm)")
            ax2.set_xlabel("Wavelength (nm)")
            q, f, t, IW, IT = self.get_results_wavelength(
                data_type=units, rep_rate=rep_rate
            )
        else:
            ax0.set_xlabel("Frequency (THz)")
            ax2.set_xlabel("Frequency (THz)")
            junkz, f, t, IW, IT = self.get_results(
                data_type=units, rep_rate=rep_rate
            )

        ax0.plot(f, IW[0], color="b", label="Initial")
        ax1.plot(t, IT[0], color="b", label="Initial")

        ax0.plot(f, IW[-1], color="r", label="Final")
        ax1.plot(t, IT[-1], color="r", label="Final")

        ax1.legend(loc="upper left", fontsize=9)

        ax1.set_xlabel("Time (ps)")

        ax0.set_ylabel("Intensity (%s)" % funits)
        ax1.set_ylabel("Intensity (%s)" % tunits)

        if "dB" in units:
            chif = np.max(IW)
            clof = np.max(IW) - 50
            chit = np.max(IT)
            clot = np.max(IT) - 80
            ylof = clof - 10
            yhif = chif + 10
            ylot = clot - 10
            yhit = chit + 10

            ax0.set_ylim(ylof, yhif)
            ax1.set_ylim(ylot, yhit)

        else:
            chif = np.max(IW)
            clof = np.min(IW)
            chit = np.max(IT)
            clot = np.min(IT)

        ax2.set_ylabel("Propagation distance (mm)")

        extf = (np.min(f), np.max(f), np.min(z), np.max(z))
        extt = (np.min(t), np.max(t), np.min(z), np.max(z))

        ax2.imshow(
            IW,
            extent=extf,
            clim=(clof, chif),
            aspect="auto",
            origin="lower",
        )
        ax3.imshow(
            IT,
            extent=extt,
            clim=(clot, chit),
            aspect="auto",
            origin="lower",
        )

        ax3.set_xlabel("Time (ps)")

        fig.tight_layout()

        def find_width_and_center(x, y, offset=10):
            def find_roots(x, y):
                s = np.abs(np.diff(np.sign(y))).astype(bool)
                return x[:-1][s] + np.diff(x)[s] / (
                    np.abs(y[1:][s] / y[:-1][s]) + 1
                )

            try:
                roots = find_roots(x, y - np.max(y) + offset)
                width = np.max(roots) - np.min(roots)
                center = (np.max(roots) + np.min(roots)) * 0.5

            except:
                width = np.max(x) - np.min(x)
                center = (np.max(x) + np.min(x)) * 0.5

            return width, center

        if not hasattr(flim, "__len__"):
            w, c = find_width_and_center(f, IW[-1], flim)
            flim = (
                c - 0.5 * w * (1 + margin),
                c + 0.5 * w * (1 + margin),
            )

        if not hasattr(tlim, "__len__"):
            w, c = find_width_and_center(t, IT[-1], tlim)
            tlim = (
                c - 0.5 * w * (1 + margin),
                c + 0.5 * w * (1 + margin),
            )

        ax2.set_xlim(flim[0], flim[1])
        ax3.set_xlim(tlim[0], tlim[1])

        for ax in (ax0, ax1):
            ax.grid(alpha=0.1, color="k")

        if show:
            plt.show()

        axs = np.array([[ax0, ax1], [ax2, ax3]])
        return fig, axs

    def calc_coherence(
        self,
        pulse_in,
        fiber,
        num_trials=5,
        n_steps=100,
        random_seed=None,
        noise_type="one_photon_freq",
        **nlse_kwargs,
    ):
        """Reproduce the native trial orchestration and coherence estimate."""

        results = []
        for num in range(0, num_trials):
            pulse = pulse_in.create_cloned_pulse()
            pulse.add_noise(noise_type=noise_type)

            y, AW, AT, pulse_out = self.propagate(
                pulse_in=pulse, fiber=fiber, n_steps=n_steps
            )

            results.append((y, AW, AT, pulse_in, pulse_out))

        for n1, (y, E1, AT, pulsein, pulseout) in enumerate(results):
            for n2, (y, E2, AT, pulsein, pulseout) in enumerate(results):
                if n1 == n2:
                    continue

                g12 = np.conj(E1) * E2 / np.sqrt(
                    np.abs(E1) ** 2 * np.abs(E2) ** 2
                )
                if "g12_stack" not in locals():
                    g12_stack = g12
                else:
                    g12_stack = np.dstack((g12, g12_stack))

        g12W = np.abs(np.mean(g12_stack, axis=2))

        return g12W, results


def NLSE(
    pulse: Pulse,
    fiber: Fiber,
    nsaves: int = 200,
    atol: float = 1e-6,
    rtol: float = 1e-6,
    reload_fiber: bool = False,
    raman: bool = False,
    custom_raman: tuple[float, float, float] | str = "dudley",
    shock: bool = True,
    integrator: str = "lsoda",
    print_status: bool = True,
    max_steps: int = 10000,
) -> PulseData:
    """Reproduce ``laserfun.NLSE`` for the admitted SciPy integrators."""

    time_ps = pulse.t_ps
    temporal_field = pulse.at
    center_angular_frequency = pulse.centerfrequency_THz * 2 * np.pi
    point_count = time_ps.size
    dt_ps = time_ps[1] - time_ps[0]

    # The source deliberately uses an inclusive linspace here, unlike Pulse.v_THz.
    relative_angular_frequency = 2 * np.pi * np.linspace(
        -0.5 / dt_ps, 0.5 / dt_ps, point_count
    )
    fiber_length = fiber.length

    def load_fiber(current_fiber: Fiber, z_position: float = 0):
        gamma_value = current_fiber.get_gamma(z_position)
        propagation_constant = current_fiber.get_B(pulse, z_position)
        loss = np.log(10 ** (current_fiber.get_alpha(z_position) * 0.1))
        operator = 1j * propagation_constant - loss * 0.5

        if center_angular_frequency > 0 and shock:
            gamma_value = gamma_value / center_angular_frequency
            frequency = relative_angular_frequency + center_angular_frequency
        else:
            frequency = 1 + relative_angular_frequency * 0

        operator = fftshift(operator)
        frequency = fftshift(frequency)
        return operator, frequency, gamma_value

    linear_operator, frequency_factor, gamma = load_fiber(fiber)

    if raman:
        if custom_raman == "dudley":
            raman_fraction = 0.18
            raman_time_1 = 0.0122
            raman_time_2 = 0.032
        elif custom_raman != [0, 0, 0] and all(
            isinstance(value, float) for value in custom_raman
        ):
            raman_fraction, raman_time_1, raman_time_2 = map(
                float, custom_raman
            )
        else:
            raise ValueError(
                "Invalid custom_raman format. Use 'dudley' or a 3-float tuple."
            )
        raman_time = (
            (raman_time_1**2 + raman_time_2**2)
            / raman_time_1
            / raman_time_2**2
            * np.exp(-time_ps / raman_time_2)
            * np.sin(time_ps / raman_time_1)
        )
        raman_time[time_ps < 0] = 0
        raman_spectrum = point_count * ifft(fftshift(raman_time))
    elif not raman:
        raman_fraction = 0
        raman_spectrum = 0
    else:
        raise ValueError("Raman method not supported")

    def rhs(z_position: float, interaction_spectrum: np.ndarray) -> np.ndarray:
        nonlocal linear_operator, frequency_factor, gamma

        if reload_fiber:
            linear_operator, frequency_factor, gamma = load_fiber(
                fiber, z_position
            )

        field_t = fft(
            interaction_spectrum * np.exp(linear_operator * z_position)
        )
        intensity_t = np.abs(field_t) ** 2
        if np.isclose(raman_fraction, 0):
            nonlinear_response = ifft(field_t * intensity_t)
        else:
            raman_convolution = (
                dt_ps
                * raman_fraction
                * fft(ifft(intensity_t) * raman_spectrum)
            )
            nonlinear_response = ifft(
                field_t
                * (
                    (1 - raman_fraction) * intensity_t
                    + raman_convolution
                )
            )
        return (
            1j
            * gamma
            * frequency_factor
            * nonlinear_response
            * np.exp(-linear_operator * z_position)
        )

    z = np.linspace(0, fiber_length, nsaves)
    interaction_spectrum = ifft(temporal_field.astype("complex128"))
    AW = np.zeros((z.size, interaction_spectrum.size), dtype="complex128")
    AW[0] = interaction_spectrum

    if fiber_length <= 1e-15:
        for index in range(1, len(z)):
            AW[index] = interaction_spectrum

        AT = np.zeros_like(AW)
        for index in range(len(z)):
            AT[index, :] = fft(AW[index])
            AW[index, :] = fftshift(AW[index])

        pulse_out = pulse.create_cloned_pulse()
        pulse_out.at = AT[-1]
        return PulseData(z, AW, AT, pulse, pulse_out, fiber)

    integrator_state = complex_ode(rhs).set_integrator(
        integrator, atol=atol, rtol=rtol, nsteps=max_steps
    )
    integrator_state.set_initial_value(interaction_spectrum, z[0])

    # The source allocates this array twice; preserve only the observable result.
    AW = np.zeros((z.size, interaction_spectrum.size), dtype="complex128")
    AW[0] = interaction_spectrum
    start_time = time.time()

    for count, z_position in enumerate(z[1:]):
        if print_status:
            print(
                "% 6.1f%% - %.3e m - %.1f seconds"
                % (
                    (z_position / z[-1]) * 100,
                    z_position,
                    time.time() - start_time,
                )
            )
        if not integrator_state.successful():
            raise Exception(
                f"Integrator failed at z={z_position:.4e} m! Try increasing "
                f"max_steps (current={max_steps}), npts, time_window, or "
                "adjusting tolerances."
            )
        AW[count + 1] = integrator_state.integrate(z_position)

    AT = np.zeros_like(AW)
    for index in range(len(z)):
        AW[index] = AW[index] * np.exp(linear_operator.transpose() * z[index])
        AT[index, :] = fft(AW[index])
        AW[index, :] = fftshift(AW[index])

    pulse_out = pulse.create_cloned_pulse()
    pulse_out.at = AT[-1]
    return PulseData(z, AW, AT, pulse, pulse_out, fiber)


__all__ = ["NLSE", "PulseData", "dB"]
