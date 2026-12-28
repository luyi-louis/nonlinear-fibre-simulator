"""Corrections of laserfun, applied over the faithful port ``compat.laserfun``.  ps, m, W, rad/ps; A(t) = sum A(v) exp(-i v t).

Call ``laserfun.NLSE`` by its module inside the ``with`` block: a name imported before keeps the port.
"""

import time

import numpy as np
from scipy.fftpack import fft, fftshift, ifft
from scipy.integrate import complex_ode, cumulative_trapezoid
from scipy.interpolate import InterpolatedUnivariateSpline

from . import Corrections
from ..compat import laserfun as port
from ..compat.laserfun import propagation
from ..compat.laserfun.fiber import Fiber
from ..compat.laserfun.propagation import PulseData
from ..compat.laserfun.pulse import C_M_PER_S, Pulse

PLANCK = 6.62607015e-34
corrections = c = Corrections("laserfun")
c.declare("varying-fibre", "gives each point the local dispersion and loss over the whole distance: exp(L(z) z)")
c.declare("noise", "adds h f df with f and df times 1e-12, instead of the square root of h f df in hertz")
c.declare("light-speed", "takes 3e8 m/s in the D and n formats and in the power per nanometre")
c.declare("shock-grid", "stretches the grid of the self-steepening factor: half a line at the centre, one at the end")
c.declare("chirp-frequency", "stops when the chirp is asked about another frequency than the centre")
c.declare("frog-axis", "centres the second-harmonic FROG on the fundamental")
c.declare("time-label", "writes mW/sec on an axis in mW/ps")


class Accumulated:
    """Integral of L(z) from 0, for a reference linear between points; intervals are halved until it is within 0.1 rad of L.
    A section shorter than half the output spacing can be missed: raise ``nsaves``."""

    def __init__(self, load, first, z):
        zs, Ls = [0.0], [first]
        for end in z[1:]:
            todo = [(end, load(end))]
            while todo:
                z1, L1 = todo[-1]
                h = z1 - zs[-1]
                middle = load(z1 - h / 2)
                if np.max(abs(middle - (Ls[-1] + L1) / 2)) * h > 0.1 and len(zs) < 10 * len(z):
                    todo.append((z1 - h / 2, middle))
                else:
                    zs.append(z1), Ls.append(L1), todo.pop()
        self.z, self.L, self.sum = np.array(zs), np.array(Ls), np.zeros((len(zs), len(first)), complex)
        self.sum[1:] = np.cumsum((self.L[1:] + self.L[:-1]) / 2 * np.diff(self.z)[:, None], axis=0)

    def __call__(self, z):
        """The integral, and the reference operator at z."""
        i = min(np.searchsorted(self.z, z, side="right"), len(self.z) - 1) - 1
        s, slope = z - self.z[i], (self.L[i + 1] - self.L[i]) / (self.z[i + 1] - self.z[i])
        return self.sum[i] + self.L[i] * s + slope * s**2 / 2, self.L[i] + slope * s


@c.replace({"varying-fibre", "shock-grid"}, (propagation, "NLSE"), (port, "NLSE"))
def _(original):
    def NLSE(pulse, fiber, nsaves=200, atol=1e-6, rtol=1e-6, reload_fiber=False, raman=False, custom_raman="dudley", shock=True, integrator="lsoda", print_status=True, max_steps=10000):
        length, varying = fiber.length, c.on("varying-fibre") and reload_fiber and nsaves > 1
        if length <= 1e-15 or not (varying or shock and c.on("shock-grid")):
            return original(pulse, fiber, nsaves, atol, rtol, reload_fiber, raman, custom_raman, shock, integrator, print_status, max_steps)
        t, w0 = pulse.t_ps, pulse.centerfrequency_THz * 2 * np.pi
        n, dt = t.size, t[1] - t[0]
        v = pulse.v_THz if c.on("shock-grid") else 2 * np.pi * np.linspace(-0.5 / dt, 0.5 / dt, n)  # corrected: the grid of the field
        shock = shock and w0 > 0
        w = fftshift(v + w0 if shock else np.ones(n))

        def load(z=0):
            gamma = fiber.get_gamma(z)
            B = fiber.get_B(pulse, z)
            return fftshift(1j * B - np.log(10 ** (fiber.get_alpha(z) * 0.1)) * 0.5), gamma / w0 if shock else gamma

        L, gamma = load()
        fr = R = 0
        if raman:
            if custom_raman == "dudley":
                fr, t1, t2 = 0.18, 0.0122, 0.032
            elif custom_raman != [0, 0, 0] and all(isinstance(x, float) for x in custom_raman):
                fr, t1, t2 = custom_raman
            else:
                raise ValueError("Invalid custom_raman format. Use 'dudley' or a 3-float tuple.")
            h = (t1**2 + t2**2) / t1 / t2**2 * np.exp(-t / t2) * np.sin(t / t1)
            h[t < 0] = 0
            R = n * ifft(fftshift(h))
        z = np.linspace(0, length, nsaves)
        total = Accumulated(lambda x: load(x)[0], L, z) if varying else lambda x: (L * x, L)  # corrected: int_0^z L dz'

        def rhs(x, a):
            nonlocal L, gamma
            if reload_fiber:
                L, gamma = load(x)
            phase, reference = total(x)
            A = fft(a * np.exp(phase))
            P = abs(A) ** 2
            m = ifft(A * P) if np.isclose(fr, 0) else ifft(A * ((1 - fr) * P + dt * fr * fft(ifft(P) * R)))
            d = 1j * gamma * w * m * np.exp(-phase)
            return d + (L - reference) * a if varying else d  # corrected: what the reference leaves

        solver = complex_ode(rhs).set_integrator(integrator, atol=atol, rtol=rtol, nsteps=max_steps, max_step=length / (nsaves - 1) if varying else 0)
        AW = np.zeros((z.size, n), complex)
        AW[0] = ifft(pulse.at.astype(complex))
        solver.set_initial_value(AW[0], 0.0)
        start = time.time()
        for i, x in enumerate(z[1:], 1):
            if print_status:
                print("% 6.1f%% - %.3e m - %.1f seconds" % (x / z[-1] * 100, x, time.time() - start))
            if not solver.successful():
                raise Exception(f"Integrator failed at z={x:.4e} m! Try increasing max_steps (current={max_steps}), npts, time_window, or adjusting tolerances.")
            AW[i] = solver.integrate(x)
        for i, x in enumerate(z[1:], 1):
            AW[i] = AW[i] * np.exp(total(x)[0])  # corrected: the same integral
        out = pulse.create_cloned_pulse()
        AT = np.array([fft(a) for a in AW])
        out.at = AT[-1]
        return PulseData(z, fftshift(AW, axes=1), AT, pulse, out, fiber)

    return NLSE


@c.replace("noise", (Pulse, "add_noise"))
def _(original):
    def add_noise(self, noise_type="sqrt_N_freq"):
        f = np.maximum(self.f_THz, 0) * 1e12  # corrected: THz to Hz; no photon at a negative frequency
        photon = PLANCK * f * self.df_THz * 1e12  # corrected: |aw|^2 of one photon per bin
        size, phase = np.random.normal(size=self.npts), np.random.uniform(size=self.npts) * 2 * np.pi
        if noise_type == "sqrt_N_freq":
            number = np.sqrt(np.divide(abs(self.aw) ** 2, photon, out=np.zeros(self.npts), where=photon > 0))
        elif noise_type == "one_photon_freq":
            number = 1
        else:
            raise ValueError("noise_type not recognized.")
        self.aw = self.aw + size * np.sqrt(number * photon) * np.exp(1j * phase)  # corrected: square root

    return add_noise


@c.replace("light-speed", (Fiber, "get_B"))
def _(original):
    def get_B(self, pulse, z=0):
        kind = self.fiberspecs["dispersion_format"]
        if kind not in ("D", "n"):
            return original(self, pulse, z)
        if self.dispersion_changes_with_z:
            self.x, self.y = self.dispersion_function(z)
        for name, table in (("wavelength", self.x), (kind, self.y)):
            if not np.all(np.isfinite(table)):
                raise ValueError(f"Invalid {name} array: {table}")
        x, index = self.x * 1e-9, self.y
        if kind == "D":  # n'' = -c D / wavelength
            index = cumulative_trapezoid(cumulative_trapezoid(-C_M_PER_S * self.y * 1e-6 / x, x, initial=0), x, initial=0)  # corrected: c
        w = 2 * np.pi * 1e-12 * C_M_PER_S / x  # corrected: c, as in Pulse.w_THz
        B = InterpolatedUnivariateSpline(w[::-1], (index * 2 * np.pi / x)[::-1])(pulse.w_THz)
        middle = np.argmin(abs(pulse.v_THz))
        B = B - (np.gradient(B) / np.gradient(pulse.w_THz))[middle] * pulse.v_THz - B[middle]
        if not np.all(np.isfinite(B)):
            raise ValueError("Beta array invalid. Check dispersion parameters.")
        return B

    return get_B


@c.replace("light-speed", (Pulse, "psd"))
def _(original):
    def psd(self, units="W", rep_rate=1):
        value, ratio = original(self, units, rep_rate), C_M_PER_S / 3e8
        return {"mW/nm": value * ratio, "dBm/nm": value + 10 * np.log10(ratio)}.get(units, value)

    return psd


@c.replace("chirp-frequency", (Pulse, "chirp_pulse_W"))
def _(original):
    def chirp(self, GDD, TOD=0, FOD=0.0, w0_THz=None):
        if w0_THz is None:
            return original(self, GDD, TOD, FOD)
        V = self.w_THz - w0_THz
        self.aw = self.aw * np.exp(1j * (GDD / 2 * V**2 + TOD / 6 * V**3 + FOD / 24 * V**4))  # corrected: aw, not AW

    return chirp


@c.replace("frog-axis", (Pulse, "spectrogram"))
def _(original):
    def spectrogram(self, gate_type="xfrog", *a, **k):
        if gate_type == "frog":  # corrected: E(t) E(t - delay) is at twice the carrier
            self = self.create_cloned_pulse()
            self.centerfrequency_THz *= 2
        return original(self, gate_type, *a, **k)

    return spectrogram


@c.replace("time-label", (PulseData, "plot"))
def _(original):
    def plot(self, flim=30, tlim=50, margin=0.2, wavelength=False, show=True, units="intensity", rep_rate=1e8):
        fig, axs = original(self, flim, tlim, margin, wavelength, False, units, rep_rate)
        label = axs[0, 1].get_ylabel()
        axs[0, 1].set_ylabel(label if units == "intensity" else label.replace("/sec", "/ps"))  # corrected
        if show:
            propagation.plt.show()
        return fig, axs

    return plot
