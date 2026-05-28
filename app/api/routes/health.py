"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.response import HealthResponse


router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")
