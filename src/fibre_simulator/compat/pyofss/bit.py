"""Faithful bit containers and PRBS generator from GPL ``pyofss``."""

from __future__ import annotations

import copy
import random


class Bit:
    def __init__(
        self,
        position=0.5,
        width=10.0,
        peak_power=1e-3,
        offset_nu=0.0,
        m=1,
        C=0.0,
        initial_phase=0.0,
        channel=0,
        using_fwhm=False,
    ):
        self.data = {
            "position": position,
            "width": width,
            "peak_power": peak_power,
            "offset_nu": offset_nu,
            "m": m,
            "C": C,
            "initial_phase": initial_phase,
            "channel": channel,
            "using_fwhm": using_fwhm,
        }

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __delitem__(self, key):
        del self.data[key]

    def __call__(self):
        return self.data


def generate_bitstream():
    return [Bit()]


class Bit_stream:
    def __init__(self):
        self.bits = []
        self.prbs = []

    def __getitem__(self, key):
        return self.bits[key]

    def add(self, bit):
        self.bits.append(bit)

    def __add__(self, bit):
        self.add(bit)


def generate_prbs(domain, bit=Bit(), power_jitter=0, ghost_power=0):
    if not (0 <= power_jitter <= 100):
        raise Exception(
            "power_jitter is out of range. Must be in [0, 100]"
        )

    if not (0 <= ghost_power <= 100):
        raise Exception("ghost_power is out of range. Must be in [0, 100]")

    mean_peak_power = bit["peak_power"]
    one_range = (
        mean_peak_power * (1.0 - 0.01 * power_jitter),
        mean_peak_power * (1.0 + 0.01 * power_jitter),
    )
    ghost_range = (0.0, 0.01 * ghost_power * mean_peak_power)
    relative_position = bit["position"]

    bit_stream = []
    for b in range(0, domain.total_bits):
        is_one = random.randint(0, 1)
        if is_one:
            peak_power = random.uniform(*one_range)
        else:
            peak_power = random.uniform(*ghost_range)

        next_bit = copy.deepcopy(bit)
        next_bit["peak_power"] = peak_power
        next_bit["position"] = (b + relative_position) / domain.total_bits
        bit_stream.append(next_bit)

    return bit_stream


__all__ = ["Bit", "Bit_stream", "generate_bitstream", "generate_prbs"]
