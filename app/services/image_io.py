"""Image decoding helpers for the API layer."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.exceptions import InvalidImageError


SUPPORTED_FORMATS: frozenset[str] = frozenset({"jpg", "jpeg", "png"})


def decode_image_bytes(data: bytes, filename: str | None = None) -> np.ndarray:
    """Decode raw upload bytes into a BGR uint8 ndarray.

    Raises ``InvalidImageError`` if the bytes are empty, the extension is
    unsupported, or OpenCV cannot decode the buffer.
    """
    if not data:
        raise InvalidImageError("Empty file upload.")

    if filename:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext and ext not in SUPPORTED_FORMATS:
            raise InvalidImageError(
                f"Unsupported image format {ext!r}. "
                f"Allowed: {sorted(SUPPORTED_FORMATS)}"
            )

    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("Could not decode image bytes.")
    return image
