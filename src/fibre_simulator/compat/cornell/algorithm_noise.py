"""CPU shot-noise kernels faithful to the GPL-v3 Cornell MMTools source."""

from __future__ import annotations

import math
import random

import numpy as np

from ._step_arithmetic import fft, product


_ZIGGURAT_SIZE = 256
_ZIGGURAT_R = 3.6541528853610088
_ZIGGURAT_INV_R = 0.27366123732975828
_ZIGGURAT_AREA = 0.00492867323399
_ZIGGURAT_NMANTISSA = 9007199254740992.0


def _build_ziggurat_tables():
    integers = np.empty(_ZIGGURAT_SIZE, dtype=np.uint64)
    widths = np.empty(_ZIGGURAT_SIZE, dtype=np.float64)
    densities = np.empty(_ZIGGURAT_SIZE, dtype=np.float64)

    x_previous = _ZIGGURAT_R
    widths[-1] = x_previous / _ZIGGURAT_NMANTISSA
    densities[-1] = math.exp(-0.5 * x_previous * x_previous)
    integers[0] = int(
        x_previous
        * densities[-1]
        / _ZIGGURAT_AREA
        * _ZIGGURAT_NMANTISSA
    )
    widths[0] = (
        _ZIGGURAT_AREA / densities[-1] / _ZIGGURAT_NMANTISSA
    )
    densities[0] = 1.0
    for index in range(_ZIGGURAT_SIZE - 2, 0, -1):
        x = math.sqrt(
            -2.0
            * math.log(
                _ZIGGURAT_AREA / x_previous + densities[index + 1]
            )
        )
        integers[index + 1] = int(
            x / x_previous * _ZIGGURAT_NMANTISSA
        )
        widths[index] = x / _ZIGGURAT_NMANTISSA
        densities[index] = math.exp(-0.5 * x * x)
        x_previous = x
    integers[1] = 0
    return integers, widths, densities


_ZIGGURAT_INTEGERS, _ZIGGURAT_WIDTHS, _ZIGGURAT_DENSITIES = (
    _build_ziggurat_tables()
)
_NORMAL_RNG = random.Random()


def _seed_octave_rng(seed):
    """Seed Octave's independent uniform and normal MT19937 streams."""

    random.seed(seed, version=2)
    _NORMAL_RNG.seed(seed, version=2)


def _mt19937_state(generator):
    """Return the 624 MT words and Octave-normalized word position."""

    state = generator.getstate()[1]
    return np.asarray(state[:624], dtype=np.uint32), int(state[624])


def _uniform_state():
    return _mt19937_state(random)


def _normal_state():
    return _mt19937_state(_NORMAL_RNG)


def _uniform_open_interval():
    while True:
        high = _NORMAL_RNG.getrandbits(32) >> 5
        low = _NORMAL_RNG.getrandbits(32) >> 6
        if high != 0 or low != 0:
            return (
                high * 67108864.0 + low
            ) / _ZIGGURAT_NMANTISSA


def _normal_scalar():
    while True:
        low = _NORMAL_RNG.getrandbits(32)
        high = _NORMAL_RNG.getrandbits(32) & 0x003FFFFF
        integer = (high << 32) | low
        magnitude = integer >> 1
        index = magnitude & 0xFF
        value = (
            -float(magnitude) if integer & 1 else float(magnitude)
        ) * _ZIGGURAT_WIDTHS[index]
        if magnitude < _ZIGGURAT_INTEGERS[index]:
            return value
        if index == 0:
            while True:
                x = -_ZIGGURAT_INV_R * math.log(
                    _uniform_open_interval()
                )
                y = -math.log(_uniform_open_interval())
                if y + y > x * x:
                    break
            if magnitude & 0x100:
                return -_ZIGGURAT_R - x
            return _ZIGGURAT_R + x
        if (
            (_ZIGGURAT_DENSITIES[index - 1]
             - _ZIGGURAT_DENSITIES[index])
            * _uniform_open_interval()
            + _ZIGGURAT_DENSITIES[index]
            < math.exp(-0.5 * value * value)
        ):
            return value


def _dimensions(*values):
    dimensions = []
    for value in values:
        scalar = np.asarray(value).item()
        integer = int(scalar)
        if integer != scalar or integer < 0:
            raise ValueError("dimensions must be non-negative integers")
        dimensions.append(integer)
    return tuple(dimensions)


def _uniform_array(shape):
    count = math.prod(shape)
    values = np.fromiter(
        (random.random() for _ in range(count)),
        dtype=np.float64,
        count=count,
    )
    return values.reshape(shape, order="F")


def _normal_array(shape):
    count = math.prod(shape)
    values = np.fromiter(
        (_normal_scalar() for _ in range(count)),
        dtype=np.float64,
        count=count,
    )
    return values.reshape(shape, order="F")


def _member(structure, name):
    return structure[name]


def input_pulse_shot_noise(sim, Omega, Nt, dt, fields):
    """Add Cornell's randomly phased photon-bin noise on the CPU."""

    if bool(np.asarray(_member(sim, "gpu_yes")).item()):
        raise NotImplementedError(
            "Cornell's gpuArray shot-noise branch is outside the CPU profile"
        )

    result = np.array(fields, copy=True)
    photons = np.asarray(_member(sim, "num_photon_noise_per_bin")).item()
    if photons == 0:
        return result

    point_count, = _dimensions(Nt)
    hbar = 6.62607015e-34 / 2 / np.pi * 1e24
    intensity = (
        hbar
        * (np.asarray(Omega) + 2 * np.pi * _member(sim, "f0"))
        / (np.asarray(Nt) * np.asarray(dt))
        * photons
    )
    intensity = np.array(intensity, copy=True)
    intensity[intensity < 0] = 0
    amplitude = np.sqrt(intensity)

    mode_count = result.shape[1] if result.ndim >= 2 else 1
    phase = np.exp(
        1j * 2 * np.pi * _uniform_array((point_count, mode_count))
    )
    if result.ndim <= 2:
        noise = amplitude * phase
    else:
        amplitude = np.asarray(amplitude)
        if amplitude.ndim == 1:
            amplitude = amplitude.reshape(point_count, 1)
        noise = (amplitude * phase).reshape(
            (point_count, mode_count) + (1,) * (result.ndim - 2)
        )
    return np.fft.fft(np.fft.ifft(result, axis=0) + noise, axis=0)


def _repeat_mpa(realization, repetitions):
    scalar = np.asarray(repetitions).item()
    integer = int(scalar)
    if integer != scalar or integer < 0:
        raise ValueError("repetition factors must be non-negative integers")
    if integer == 0:
        return np.empty(
            (realization.shape[0], 0, realization.shape[2]),
            dtype=np.float64,
        )
    return np.tile(realization, (1, integer, 1))


def shot_noise(Nt, dt, sim, num_modes):
    """Construct Cornell's RK4IP- or MPA-shaped equation shot noise."""

    point_count, mode_count = _dimensions(Nt, num_modes)
    time_window = np.asarray(Nt) * np.asarray(dt)
    frequency_indices = np.arange(
        -np.floor(np.asarray(Nt) / 2),
        np.floor((np.asarray(Nt) - 1) / 2) + 1,
    )
    frequency = np.fft.ifftshift(
        (frequency_indices / time_window).reshape(point_count, 1),
        axes=0,
    )
    real_frequency = (
        frequency + np.asarray(_member(sim, "f0"))
    ) * 1e12
    real_frequency = np.array(real_frequency, copy=True)
    real_frequency[real_frequency < 0] = 0
    amplitude = np.emath.sqrt(
        6.62607015e-34
        * real_frequency
        / (time_window * 1e-12)
    )

    if _member(sim, "step_method") == "RK4IP":
        shape = (point_count, mode_count)
        normal = _normal_array(shape)
        phase = np.exp(1j * 2 * np.pi * _uniform_array(shape))
        return fft(product(amplitude * normal, phase))

    shape = (point_count, 1, mode_count)
    normal = _normal_array(shape)
    phase = np.exp(1j * 2 * np.pi * _uniform_array(shape))
    realization = fft(
        product(amplitude.reshape(point_count, 1, 1) * normal, phase)
    )
    repetitions = _member(_member(sim, "MPA"), "M") + 1
    return _repeat_mpa(realization, repetitions)


__all__ = ["input_pulse_shot_noise", "shot_noise"]
