"""Uvicorn entrypoint.

Run:
    uvicorn main:app --reload
"""

from app.api.server import app

__all__ = ["app"]
