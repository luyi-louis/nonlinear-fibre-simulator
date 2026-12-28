"""Source-isolated compatibility ports from ``pyraytrace`` 0.1.0."""

from .lens import Lens
from .paraxial import ParaxialElement, Ray
from .paraxial_optics import Mirror, ThinLens
from .paraxial_planes import Aperture, Object, Plane
from .paraxial_system import ParaxialSystem
from .prism import Prism
from .sphere import Sphere

__all__ = (
    "Plane",
    "Ray",
    "Sphere",
    "Prism",
    "Lens",
    "ThinLens",
    "ParaxialElement",
    "Mirror",
    "Aperture",
    "Object",
    "ParaxialSystem",
)
