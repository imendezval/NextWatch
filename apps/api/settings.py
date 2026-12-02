"""Runtime settings for the API, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_DB_URL = "sqlite:///data/app/nextwatch.db"
DEFAULT_CURATED_DIR = "data/curated"
DEFAULT_SKIP_RESURFACE_DAYS = 30
DEFAULT_SKIP_MAX_RESURFACES = 2
DEFAULT_DECK_POLICY = "deck-v1"
DECK_POLICIES = ("deck-v1", "random-v0")
DEFAULT_FEATURES_PATH = "data/features/item_vectors.npz"
DEFAULT_PARAMS_PATH = "params.yaml"


@dataclass(frozen=True)
class Settings:
    db_url: str = DEFAULT_DB_URL
    curated_dir: str = DEFAULT_CURATED_DIR
    skip_resurface_days: int = DEFAULT_SKIP_RESURFACE_DAYS
    skip_max_resurfaces: int = DEFAULT_SKIP_MAX_RESURFACES
    deck_policy: str = DEFAULT_DECK_POLICY
    features_path: str = DEFAULT_FEATURES_PATH  # manifest.json sits next to it
    params_path: str = DEFAULT_PARAMS_PATH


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
        deck_policy=os.environ.get("NEXTWATCH_DECK_POLICY", DEFAULT_DECK_POLICY),
        features_path=os.environ.get("NEXTWATCH_FEATURES_PATH", DEFAULT_FEATURES_PATH),
        params_path=os.environ.get("NEXTWATCH_PARAMS_PATH", DEFAULT_PARAMS_PATH),
    )


def validate_deck_policy(name: str) -> str:
    """The deck policy name, or a ValueError naming the allowed values."""
    if name not in DECK_POLICIES:
        raise ValueError(
            f"NEXTWATCH_DECK_POLICY must be one of {', '.join(DECK_POLICIES)}, got {name!r}"
        )
    return name
