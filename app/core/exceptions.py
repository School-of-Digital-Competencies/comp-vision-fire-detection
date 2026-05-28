"""Domain-specific exceptions surfaced by the API layer."""


class FireDetectionError(Exception):
    """Base class for all project-specific errors."""


class InvalidImageError(FireDetectionError):
    """Raised when uploaded bytes cannot be decoded as a supported image."""


class PipelineError(FireDetectionError):
    """Raised when a pipeline stage fails irrecoverably."""
