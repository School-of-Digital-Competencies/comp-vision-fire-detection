"""Strategy interface for the ENHANCE stage.

An ``EnhancerBase`` takes a BGR image and returns an enhanced BGR image of
the same shape and dtype. Stack multiple enhancers via ``CompositeEnhancer``.

# FUTURE:
# Add learned enhancement (e.g. Retinex, low-light CNN, dehazing) by
# subclassing EnhancerBase and registering the new strategy name in
# pipeline.py::build_enhancer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class EnhancerBase(ABC):
    """Interface every enhancement strategy must implement."""

    name: str = "base"

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """Return an enhanced BGR image (uint8) of the same shape as input."""
