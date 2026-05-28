"""Composite enhancer + factory that reads ``settings.raw["enhance"]``."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.pipeline.enhance.base import EnhancerBase
from app.pipeline.enhance.clahe import CLAHEEnhancer
from app.pipeline.enhance.gamma import GammaCorrectionEnhancer
from app.pipeline.enhance.gaussian import GaussianBlurEnhancer


class CompositeEnhancer(EnhancerBase):
    """Applies a sequence of enhancers in order."""

    name = "composite"

    def __init__(self, stages: list[EnhancerBase]) -> None:
        self.stages = stages

    def apply(self, image: np.ndarray) -> np.ndarray:
        out = image
        for stage in self.stages:
            out = stage.apply(out)
        return out


_REGISTRY: dict[str, type[EnhancerBase]] = {
    GaussianBlurEnhancer.name: GaussianBlurEnhancer,
    CLAHEEnhancer.name: CLAHEEnhancer,
    GammaCorrectionEnhancer.name: GammaCorrectionEnhancer,
    # FUTURE: register learned enhancers here.
}


def build_enhancer(cfg: dict[str, Any]) -> EnhancerBase:
    """Build a CompositeEnhancer from the ``enhance`` config block."""
    names: list[str] = list(cfg.get("strategies", []))
    stages: list[EnhancerBase] = []
    for name in names:
        if name not in _REGISTRY:
            raise ValueError(f"Unknown enhance strategy: {name!r}")
        params = cfg.get(name, {}) or {}
        stages.append(_REGISTRY[name](**params))
    return CompositeEnhancer(stages)
