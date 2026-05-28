"""Strategy interface for the CLEAN stage.

A cleaner takes a binary mask and removes noise / fills small holes.

# FUTURE:
# Alternative cleaners could use guided filtering, CRF post-processing, or
# learned refinement. Add new strategies as subclasses of CleanerBase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class CleanerBase(ABC):
    name: str = "base"

    @abstractmethod
    def clean(self, mask: np.ndarray) -> np.ndarray:
        """Return a cleaned ``uint8`` binary mask of the same shape as input."""
