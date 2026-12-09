"""Deck policies behind /deck.

`random-v0` (Phase 4) is `select_deck`, kept as the fallback. `deck-v1` (Phase 5) lives
in `apps.recsys.deck`: this module only loads it once at startup (`load_deck_engine`) and
adapts database rows into a `UserState` (`to_user_state`). No scoring or mixing here.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml  # type: ignore[import-untyped]

from apps.api.settings import Settings
from apps.features.io import load_item_vectors, normalized_rows
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.deck.mixer import DeckPolicy, build_deck_policy
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState

logger = logging.getLogger(__name__)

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


# --- deck-v1: adapter and loader ---------------------------------------------------------------


class FeedbackState(DeckState, Protocol):
    """The `user_item_state` columns the adapter reads (a `UserItemState` row fits).

    A row may also carry `superstar: bool`; it is read with getattr (see `_action`)
    so rows without that column still fit this protocol.
    """

    preference: str
    on_watchlist: bool
    updated_at: datetime


def _action(state: FeedbackState) -> Action:
    """The row's current state as a policy action (not the raw last event)."""
    if state.preference == "like":
        # getattr: `superstar` is a newer column; rows without it are plain likes.
        return Action.SUPERSTAR if getattr(state, "superstar", False) else Action.LIKE
    if state.preference == "meh":
        return Action.SEEN_NEUTRAL
    if state.preference == "dislike":
        return Action.DISLIKE
    if state.preference == "not_for_me":
        return Action.NOT_FOR_ME
    if state.on_watchlist:
        return Action.WATCHLIST
    return Action.SKIP  # a plain skip, or a watchlist_remove that left no signal


def to_user_state(
    user_id: int,
    catalog_ids: Iterable[int] | np.ndarray,
    states: Mapping[int, FeedbackState],
    now: datetime,
    exclude: Collection[int],
    resurface_days: int,
    max_resurfaces: int,
    seed: int,
) -> UserState:
    """Adapt a user's `user_item_state` rows into the policy's `UserState`.

    eligible: catalog ids that pass `is_deck_eligible` and are not in `exclude`, so
    resolved films never return and skip resurfacing works as in random-v0.
    feedback: one entry per row (films outside the catalog dropped), ordered by
    (updated_at, movie_id). A skipped row that may resurface now is left out of
    feedback so the policy can show it again.
    """
    ids = np.unique(np.asarray(list(catalog_ids), dtype=np.int64))
    blocked = {int(m) for m in exclude}
    blocked.update(
        m
        for m, row in states.items()
        if not is_deck_eligible(row, now, resurface_days, max_resurfaces)
    )
    eligible = ids[
        ~np.isin(ids, np.fromiter(blocked, dtype=np.int64, count=len(blocked)))
    ]
    in_catalog = set(
        np.intersect1d(
            ids, np.fromiter(states, dtype=np.int64, count=len(states))
        ).tolist()
    )
    feedback: list[tuple[int, Action]] = []
    for movie_id, row in sorted(
        states.items(), key=lambda kv: (kv[1].updated_at, kv[0])
    ):
        if movie_id not in in_catalog:
            continue
        if row.action == "skip" and is_deck_eligible(
            row, now, resurface_days, max_resurfaces
        ):
            continue
        feedback.append((movie_id, _action(row)))
    return UserState(user_id=user_id, eligible=eligible, feedback=feedback, seed=seed)


@dataclass(frozen=True)
class DeckEngine:
    """The deck-v1 policy and what the adapter needs, built once at startup.

    items: the curated catalog index the vectors are aligned with.
    catalog_ids: sorted int64 ids of the films the API serves (equal to items.movie_ids).
    seed: `deck.seed` from params.
    """

    items: ItemIndex
    policy: DeckPolicy
    catalog_ids: np.ndarray
    seed: int


def _fallback(reason: str, fix_path: Path | str) -> None:
    logger.warning(
        "deck-v1 unavailable: %s. Restore data/features/ (%s) or set "
        "NEXTWATCH_DECK_POLICY=random-v0. Falling back to random-v0.",
        reason,
        fix_path,
    )


def load_deck_engine(
    settings: Settings, curated_dir: Path, catalog_ids: Sequence[int]
) -> DeckEngine | None:
    """Build the deck-v1 policy, read-only. None (after a WARNING) when the vectors or
    manifest are missing or their movie_ids differ from the catalog's, so the caller
    serves random-v0. An invalid `deck:` block in params raises ValueError."""
    npz = Path(settings.features_path)
    manifest = npz.with_name("manifest.json")
    params_path = Path(settings.params_path)
    for path in (npz, manifest, params_path):
        if not path.is_file():
            _fallback(f"{path} not found", path)
            return None
    cfg: dict[str, Any] = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    ids = np.asarray(sorted(catalog_ids), dtype=np.int64)
    with np.load(npz) as z:
        vector_ids = z["movie_ids"].astype(np.int64)
    if not np.array_equal(vector_ids, ids):
        _fallback(
            f"{npz} has {len(vector_ids)} movie_ids that do not match the "
            f"{len(ids)} catalog films in {curated_dir}",
            npz,
        )
        return None
    items = ItemIndex.from_paths(
        curated_dir / "catalog.parquet",
        curated_dir / "movies.parquet",
        curated_dir / "movie_genres.parquet",
    )
    if not np.array_equal(items.movie_ids, ids):
        _fallback(f"the item index of {curated_dir} differs from the catalog", npz)
        return None
    vectors = load_item_vectors(npz, manifest, cfg["features"]["weights"])
    policy = build_deck_policy(
        items,
        normalized_rows(vectors.X),
        ItemMeta.from_paths(items, curated_dir),
        cfg["deck"],
    )
    return DeckEngine(items, policy, ids, int(cfg["deck"].get("seed", 0)))
