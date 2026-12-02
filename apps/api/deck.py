"""Random deck policy (Phase 4). Phase 5 replaces select_deck; nothing else here is policy."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Protocol

import numpy as np

SOURCE = "random"
POLICY_VERSION = "random-v0"


class DeckState(Protocol):
    action: str
    skip_count: int
    last_skip_at: datetime | None


def is_deck_eligible(
    state: DeckState | None, now: datetime, resurface_days: int, max_resurfaces: int
) -> bool:
    """No state: eligible. Resolved (any non-skip action): never. Skip: after the delay, a limited number of times."""
    if state is None:
        return True
    if state.action != "skip":
        return False
    if state.skip_count > max_resurfaces or state.last_skip_at is None:
        return False
    return state.last_skip_at <= now - timedelta(days=resurface_days)


def _seed(user_id: int) -> int:
    digest = hashlib.sha256(f"{user_id}:{POLICY_VERSION}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def select_deck(
    catalog_ids: Sequence[int],
    states: Mapping[int, DeckState],
    user_id: int,
    n: int,
    now: datetime,
    exclude: Collection[int] = (),
    resurface_days: int = 30,
    max_resurfaces: int = 2,
) -> list[tuple[int, float]]:
    """Up to n eligible (movie_id, score) pairs in a fixed per-user random order.

    Every catalog film gets u ~ U[0,1) from an RNG seeded by the user, drawn over
    ids sorted ascending, so a film's u never depends on the filters applied.
    """
    ids = sorted(catalog_ids)
    scores = np.random.default_rng(_seed(user_id)).random(len(ids))
    ranked = sorted(
        zip(ids, scores.tolist(), strict=True), key=lambda pair: (-pair[1], pair[0])
    )
    excluded = set(exclude)
    deck: list[tuple[int, float]] = []
    for movie_id, score in ranked:
        if len(deck) >= n:
            break
        if movie_id in excluded:
            continue
        if not is_deck_eligible(
            states.get(movie_id), now, resurface_days, max_resurfaces
        ):
            continue
        deck.append((movie_id, score))
    return deck
