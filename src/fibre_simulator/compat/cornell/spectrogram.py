"""Literal NumPy port of Cornell calc_spectrogram up to MATLAB spectrogram."""

from __future__ import annotations

import math

import numpy as np


_LIGHT_SPEED = 299792.458  # nm/ps


def _spectrogram(x, window_size, noverlap, nfft, Fs):
    """Boundary for MATLAB ``spectrogram(..., 'centered', 'yaxis')``.

    Expected return: frequencies (nfft,), window centres (columns,), and the
    power spectral density (nfft, columns).
    """
    raise NotImplementedError("MATLAB-compatible spectrogram unavailable")


def _sum(values):
    return np.cumsum(values)[-1]


def _mean_step(values):
    return _sum(np.diff(values)) / (values.size - 1)


def _round(value):
    return math.copysign(math.floor(abs(value) + 0.5), value)


def _trapz(x, y):
    return 0.5 * _sum(np.diff(x) * (y[1:] + y[:-1]))


def _calc_rms(x, y):
    area = _trapz(x, y)
    T1 = _trapz(x, x * y) / area
    T2 = _trapz(x, x**2 * y) / area
    return np.emath.sqrt(T2 - T1**2), T1


def _interp1(x, y, xi, outside=None):
    """Linear interpolation; extrapolate the end intervals when outside is None."""
    interval = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
    slope = np.diff(y) / np.diff(x)
    result = slope[interval] * (xi - x[interval]) + y[interval]
    if outside is not None:
        result[(xi < x[0]) | (xi > x[-1])] = outside
    return result


def _interp2(x, y, z, xi, yi):
    """Bilinear interpolation on the grid (yi, xi), zero outside the domain."""
    column = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
    row = np.clip(np.searchsorted(y, yi, side="right") - 1, 0, y.size - 2)
    a = z[np.ix_(row, column)]
    b = z[np.ix_(row, column + 1)] - a
    c = z[np.ix_(row + 1, column)] - a
    d = z[np.ix_(row + 1, column + 1)] - a - b - c
    horizontal = ((xi - x[column]) / np.diff(x)[column])[None, :]
    vertical = ((yi - y[row]) / np.diff(y)[row])[:, None]
    result = a + b * horizontal + c * vertical + d * horizontal * vertical
    result[:, (xi < x[0]) | (xi > x[-1])] = 0
    result[(yi < y[0]) | (yi > y[-1]), :] = 0
    return result


def _expand_time_window(t, f, field):
    """Centre the pulse; double the window while the pulse is near its edges."""
    N = f.size
    dt = _mean_step(t)
    samples = np.arange(1, N + 1)
    shift = _round(_calc_rms(samples.astype(float), np.abs(field) ** 2)[1]) - (N // 2 + 1)
    field = np.fft.fft(np.fft.ifft(field) * np.exp(-1j * (2 * np.pi * samples / N * shift)))
    t = t + shift * dt
    t0 = t[N // 2]

    above = np.flatnonzero(np.abs(field) > np.max(np.abs(field)) / 10) + 1
    if above[0] < math.ceil(N * 3 / 8) or above[-1] > math.ceil(N * 5 / 8):
        grid = samples.astype(float)
        t = _interp1(grid, t, np.arange(1, 2 * N + 1, dtype=float))
        t = t - t[N] + t0
        f = _interp1(grid, f, 1 + 0.5 * np.arange(2 * N))
        field = np.concatenate((np.zeros(N - N // 2), field, np.zeros(N // 2)))
        return _expand_time_window(t, f, field)
    return t, f, field


def _useful_part(t, f, field):
    """Centre the spectrum, then downsample in time where the pulse allows it."""
    N = f.size
    intensity = np.abs(field) ** 2
    spectrum = np.abs(np.fft.fftshift(np.fft.ifft(field))) ** 2
    duration = _calc_rms(t, intensity)[0] * 2 * math.sqrt(2)
    ratio_t = max(1, math.floor(math.floor(duration / _mean_step(t)) / 2**6))

    bandwidth, f0 = _calc_rms(f, spectrum)
    bandwidth = bandwidth * 2 * math.sqrt(2)
    offset = f0 - f[N // 2]
    f = f + offset
    field = field * np.exp(1j * (2 * np.pi * offset * t))
    ratio_f = max(1, math.floor(abs(f[-1] - f[0]) / (bandwidth * 5)))

    ratio = min(ratio_t, ratio_f)
    field, t = field[::ratio], t[::ratio]
    first = N // 2 - t.size // 2
    return t, f[first:first + t.size], field


def _window_sizes(shortest, longest):
    """Sample ten sizes as a squared sine; Octave fills linspace from both ends."""
    half = [i * (1 / 9) for i in range(5)]
    sizes = [math.sin(value * math.pi / 2) ** 2 * (longest - shortest) + shortest
             for value in half + [1 - value for value in reversed(half)]]
    return sorted({int(_round(size)) for size in sizes})


def _fft_length(window_size):
    return max(256, 2 ** math.ceil(math.log2(window_size)))


def _normalized(psd, df, dt):
    """Normalise to the intensity and to the spectrum; blank weak rows and columns."""
    intensity = np.cumsum(psd, axis=0)[-1] * df
    intensity[intensity < np.max(intensity) / 100] = np.inf
    spectrum = np.cumsum(psd, axis=1)[:, -1] * dt
    spectrum[spectrum < np.max(spectrum) / 100] = np.inf
    return psd / intensity[None, :], psd / spectrum[:, None]


def _strong(values):
    return np.where(values < np.max(values) / 50, 0, values)


def _total(values):
    return _sum(np.cumsum(values, axis=0)[-1])


def calc_spectrogram(
    t, f, field, ignore_temporal_interference=False, tlim=(), wavelengthlim=(),
    t_feature=50, f_feature=50, plot_yes=True, lambda_or_f=True, log_yes=False,
):
    """Return ``(psd, t_spectrogram, f_spectrogram)`` of one pulse.

    Not usable alone yet: the short-time transform is MATLAB's and raises
    NotImplementedError, as does the source's default figure.
    """
    if np.asarray(plot_yes).item():
        raise NotImplementedError("Cornell spectrogram figure is outside this port")
    t_feature, f_feature = (np.asarray(value).item() for value in (t_feature, f_feature))
    lambda_or_f = bool(np.asarray(lambda_or_f).item())
    tlim, wavelengthlim = (np.asarray(value, dtype=float).reshape(-1) for value in (tlim, wavelengthlim))
    t, f, field = (np.asarray(value).reshape(-1) for value in (t, f, field))

    if not np.sum(np.abs(field) ** 2) > 0:
        # The source carries NaN through every transform and selects no point.
        return np.zeros((0, 0)), np.zeros((1, 0)), np.zeros((0, 1))

    t, f, field = _expand_time_window(t, f, field)
    t, f, field = _useful_part(t, f, field)

    c = _LIGHT_SPEED
    N = field.size
    half = N // 2
    dt = t[1] - t[0]
    Fs = 1 / dt
    with np.errstate(divide="ignore"):
        wavelength = c / f
    spectrum_f = np.abs(np.fft.fftshift(np.fft.ifft(field))) ** 2 * ((N * dt) ** 2 / 1e3)
    spectrum_lambda = spectrum_f * (c / wavelength**2)
    intensity = np.abs(field) ** 2

    f_stft = np.arange(-half, N - half) / N
    bandwidth_f, f0_pulse = _calc_rms(f_stft, _strong(spectrum_f))
    bandwidth_f = bandwidth_f * 2 * math.sqrt(2)
    control = 0 if np.asarray(ignore_temporal_interference).item() else 1
    with np.errstate(divide="ignore"):
        longest = int(max(_round(N / 10 * control), min(np.floor(f_feature / bandwidth_f), half)))
    duration, t0_pulse = _calc_rms(np.arange(N, dtype=float), _strong(intensity))
    duration = duration * 2 * math.sqrt(2)
    shortest = max(8, math.floor(duration / t_feature))

    enough_resolution = longest <= shortest
    window_size = int(_round((longest + shortest) / 2)) if enough_resolution else shortest

    def transform(size):
        nfft = _fft_length(size)
        f_tmp, t_tmp, psd = _spectrogram(np.conj(field), size, math.floor(size * 0.9), nfft, Fs)
        return f_tmp, t_tmp, psd, Fs / nfft, _mean_step(t_tmp)

    f_tmp, t_tmp, psd, df, final_dt = transform(window_size)
    if enough_resolution:
        final_df, final_f = df, f_tmp
    else:
        largest_nfft = 2 ** math.ceil(math.log2(longest))
        final_df = Fs / largest_nfft
        final_f = np.arange(-(math.ceil(largest_nfft / 2) - 1), largest_nfft // 2 + 1) * final_df
    normT, normF = _normalized(psd, df, final_dt)

    if tlim.size == 0:
        useful_t = (t0_pulse + duration * 3 * np.array([-1, 1])) * dt
    else:
        useful_t = tlim - t[0] + final_dt * np.array([-1, 1])
    if wavelengthlim.size:
        useful_f = c / wavelengthlim[[1, 0]] - f[half] + final_df * np.array([-1, 1])
    elif lambda_or_f:
        with np.errstate(divide="ignore"):
            scale = c / (f_stft * Fs + f[half])
        bandwidth_lambda, lambda0 = _calc_rms(scale, _strong(spectrum_lambda))
        limits = lambda0 + bandwidth_lambda * 2 * math.sqrt(2) * 1.5 * np.array([-1, 1])
        limits = [max(c / f[-1], limits[0]), min(limits[1], c / f[0])]
        if limits[1] < 0:  # the frequency axis crosses zero
            limits[1] = c / f[np.flatnonzero(spectrum_lambda > np.max(spectrum_lambda) / 1e4)[0]]
        useful_f = c / np.array(limits[::-1]) - f[half]
    else:
        useful_f = f0_pulse * Fs + bandwidth_f * Fs * 1.5 * np.array([-1, 1])
    final_t = t_tmp[(t_tmp > useful_t[0]) & (t_tmp < useful_t[1])]
    final_f = final_f[(final_f > useful_f[0]) & (final_f < useful_f[1])]
    t_spectrogram = final_t + t[0]
    f_spectrogram = final_f + f[half]

    normT = _interp2(t_tmp, f_tmp, normT, final_t, final_f)
    normF = _interp2(t_tmp, f_tmp, normF, final_t, final_f)
    I_spectrogram = _interp1(t, intensity, t_spectrogram, 0)[None, :]
    if enough_resolution:
        psd = normT * I_spectrogram * final_df
    else:
        max_normT = min_normT = normT
        max_normF = min_normF = normF
        for size in _window_sizes(shortest, longest)[1:]:
            f_tmp, t_tmp, psd, df, step = transform(size)
            normT, normF = (
                _interp2(t_tmp, f_tmp, values, final_t, final_f) for values in _normalized(psd, df, step))
            max_normT, min_normT = np.fmax(max_normT, normT), np.fmin(min_normT, normT)
            max_normF, min_normF = np.fmax(max_normF, normF), np.fmin(min_normF, normF)
        sf_spectrogram = _interp1(f, spectrum_f, f_spectrogram, 0)[:, None]
        T_psd = max_normT * min_normT * I_spectrogram * final_df
        F_psd = max_normF * min_normF * sf_spectrogram * final_dt
        psd = np.fmin(T_psd * (1 / _total(T_psd)), F_psd * (1 / _total(F_psd)))

    current_energy = _total(psd) * final_df * final_dt
    psd = psd * (_sum(np.abs(field) ** 2) / Fs / current_energy)
    if lambda_or_f:
        psd = psd * (c / (c / f_spectrogram) ** 2)[:, None] / 1e3
    else:
        psd = psd / 1e3
    return psd, t_spectrogram[None, :], f_spectrogram[:, None]


__all__ = ["calc_spectrogram"]
