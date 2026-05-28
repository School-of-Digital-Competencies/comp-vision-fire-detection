"""FastAPI application factory."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import detect, health
from app.config.settings import get_settings
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title=settings.api_title, version=settings.api_version)

    # Make sure the output directory exists so the static mount succeeds even
    # before the first /detect call.
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        settings.static_url,
        StaticFiles(directory=str(settings.output_dir)),
        name="static",
    )

    app.include_router(health.router)
    app.include_router(detect.router)
    return app


app = create_app()
