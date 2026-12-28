"""Storage helpers from GPL-3.0-or-later ``pyofss``.

The obsolete ``collections.Iterable`` lookup and generator passed to
``numpy.vstack`` are retained deliberately for source compatibility.
"""

from __future__ import annotations

import numpy as np

from . import field
from .field import spectral_power, temporal_power


def reduce_to_range(x, ys, first_value, last_value):
    print("Attempting to reduce storage arrays to specified range...")
    if last_value > first_value:
        def find_nearest(array, value):
            index = (np.abs(array - value)).argmin()
            return index, array[index]

        first_index, x_first = find_nearest(x, first_value)
        last_index, x_last = find_nearest(x, last_value)

        print(
            "Required range: [{0}, {1}]\nActual range: [{2}, {3}]".format(
                first_value, last_value, x_first, x_last
            )
        )

        sliced_x = x[first_index:last_index + 1]

        import collections
        if isinstance(ys[0][0], collections.Iterable):
            sliced_ys = [
                [
                    y_c0[first_index:last_index + 1],
                    y_c1[first_index:last_index + 1],
                ]
                for (y_c0, y_c1) in ys
            ]
        else:
            sliced_ys = [
                y[first_index:last_index + 1] for y in ys
            ]

        return sliced_x, sliced_ys
    else:
        print("Cannot reduce storage arrays unless last_value > first_value")


class Storage:
    def __init__(self):
        self.t = []
        self.As = []
        self.z = []
        self.nu = []
        self.step_sizes = []
        self.fft_total = 0

    @staticmethod
    def reset_fft_counter():
        field.fft_counter = 0

    def store_current_fft_count(self):
        self.fft_total = field.fft_counter

    def append(self, z, A):
        self.z.append(z)
        self.As.append(A)

    def get_plot_data(
        self,
        is_temporal=True,
        reduced_range=None,
        normalised=False,
        channel=None,
    ):
        if is_temporal:
            x = self.t
            calculate_power = temporal_power
        else:
            x = self.nu
            calculate_power = spectral_power

        if channel is not None:
            temp = [calculate_power(A[channel]) for A in self.As]
        else:
            temp = [calculate_power(A) for A in self.As]

        if normalised:
            factor = max(temp[0])
            y = [t / factor for t in temp]
        else:
            y = temp

        if reduced_range is not None:
            x, y = reduce_to_range(
                x, y, reduced_range[0], reduced_range[1]
            )

        z = self.z
        return (x, y, z)

    @staticmethod
    def find_nearest(array, value):
        index = (np.abs(array - value)).argmin()
        return index, array[index]

    def interpolate_As_for_z_values(self, zs):
        import collections

        if isinstance(self.As[0][0], collections.Iterable):
            As_c0, As_c1 = list(zip(*self.As))

            As_c0 = self.interpolate_As(zs, As_c0)
            As_c1 = self.interpolate_As(zs, As_c1)

            self.As = list(zip(As_c0, As_c1))
        else:
            self.As = self.interpolate_As(zs, self.As)

        self.z = zs

    def interpolate_As(self, zs, As):
        from scipy import interpolate

        IUS = interpolate.InterpolatedUnivariateSpline
        As = np.array(As)

        if As[0].dtype.name.startswith("complex"):
            functions = [
                (IUS(self.z, np.real(A)), IUS(self.z, np.imag(A)))
                for A in As.transpose()
            ]
            As = np.vstack(
                np.array(f(zs) + 1j * g(zs)) for f, g in functions
            ).transpose()
        else:
            functions = [IUS(self.z, A) for A in As.transpose()]
            As = np.vstack(f(zs) for f in functions).transpose()

        return As


__all__ = ["Storage", "reduce_to_range"]
