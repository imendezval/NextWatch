"""Runtime settings for the API, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_DB_URL = "sqlite:///data/app/nextwatch.db"
DEFAULT_CURATED_DIR = "data/curated"
DEFAULT_SKIP_RESURFACE_DAYS = 30
DEFAULT_SKIP_MAX_RESURFACES = 2


@dataclass(frozen=True)
class Settings:
    db_url: str = DEFAULT_DB_URL
    curated_dir: str = DEFAULT_CURATED_DIR
    skip_resurface_days: int = DEFAULT_SKIP_RESURFACE_DAYS
    skip_max_resurfaces: int = DEFAULT_SKIP_MAX_RESURFACES


def get_settings() -> Settings:
    """Build Settings from the current environment (not cached, so tests can patch env)."""
    return Settings(
        db_url=os.environ.get("NEXTWATCH_DB_URL", DEFAULT_DB_URL),
        curated_dir=os.environ.get("NEXTWATCH_CURATED_DIR", DEFAULT_CURATED_DIR),
        skip_resurface_days=int(
            os.environ.get("NEXTWATCH_SKIP_RESURFACE_DAYS", DEFAULT_SKIP_RESURFACE_DAYS)
        ),
        skip_max_resurfaces=int(
            os.environ.get("NEXTWATCH_SKIP_MAX_RESURFACES", DEFAULT_SKIP_MAX_RESURFACES)
        ),
    )
