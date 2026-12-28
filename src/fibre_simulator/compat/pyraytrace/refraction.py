"""Vector refraction faithful to the pinned ``pyraytrace`` source."""

from __future__ import annotations

import numpy as np


def refract(uvw, normal, ni, nt):
    cosine = np.dot(normal, uvw)
    if cosine < 0:
        cosine *= -1
        normal *= -1

    refractive_index = nt / ni
    a = refractive_index * cosine
    b = refractive_index**2 - 1
    disc = a**2 - b
    if disc < 0:
        out = uvw - 2 * cosine * normal
    else:
        g = -a + np.sqrt(disc)
        out = refractive_index * uvw + g * normal

    return out


__all__ = ()
