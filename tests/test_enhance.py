"""Smoke tests for the ENHANCE stage."""

from __future__ import annotations

import numpy as np

from app.config.settings import get_settings
from app.pipeline.enhance import (
    CLAHEEnhancer,
    GammaCorrectionEnhancer,
    GaussianBlurEnhancer,
    build_enhancer,
)


def test_individual_enhancers_preserve_shape_and_dtype(fire_image: np.ndarray) -> None:
    for enhancer in (
        GaussianBlurEnhancer(kernel_size=5),
        CLAHEEnhancer(clip_limit=2.0, tile_grid_size=8),
        GammaCorrectionEnhancer(gamma=1.2),
    ):
        out = enhancer.apply(fire_image)
        assert out.shape == fire_image.shape
        assert out.dtype == np.uint8


def test_composite_enhancer_from_config(fire_image: np.ndarray) -> None:
    enhancer = build_enhancer(get_settings().raw["enhance"])
    out = enhancer.apply(fire_image)
    assert out.shape == fire_image.shape
    assert out.dtype == np.uint8
