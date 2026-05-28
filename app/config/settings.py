"""Centralized settings.

Loads defaults from ``app/config/config.yaml`` and lets environment variables
override scalar paths via dotted ``ENV_NAME`` form (e.g. ``OUTPUT_DIR``,
``LOG_LEVEL``). Nested numeric tables (HSV ranges, kernels) live in YAML —
editing those via env vars is awkward and not supported.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


CONFIG_PATH = Path(__file__).parent / "config.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    """Top-level settings exposed to the rest of the app.

    The full YAML tree is kept in ``raw`` so pipeline stages can read their
    own sub-section (e.g. ``settings.raw["segment"]["fire"]``). Frequently-used
    paths are also surfaced as typed attributes for convenience.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Frequently-used scalars (env-overridable)
    output_dir: Path = Field(default=PROJECT_ROOT / "outputs")
    log_level: str = Field(default="INFO")
    api_title: str = "Fire/Smoke Detection API"
    api_version: str = "0.1.0"
    static_url: str = "/static"

    # Full YAML tree
    raw: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        data = _load_yaml()

        output_dir_str = data.get("paths", {}).get("output_dir", "outputs")
        output_dir = Path(output_dir_str)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

        return cls(
            output_dir=output_dir,
            log_level=data.get("logging", {}).get("level", "INFO"),
            api_title=data.get("api", {}).get("title", "Fire/Smoke Detection API"),
            api_version=data.get("api", {}).get("version", "0.1.0"),
            static_url=data.get("api", {}).get("static_url", "/static"),
            raw=data,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.load()
