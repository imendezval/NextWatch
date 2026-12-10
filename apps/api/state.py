"""Pure derivation of per-(user, movie) state from the event log.

No database, no IO. The event log is the source of truth and ``user_item_state`` is
always rebuildable by ``derive_states``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

ACTIONS = frozenset(
    {
        "like",
        "dislike",
        "watchlist",
        "not_for_me",
        "skip",
        "undo",
        "watched_like",
        "watched_dislike",
        "watchlist_remove",
        "meh",
        "superstar",
        "watched_meh",
        "watched_superstar",
    }
)
# Actions the detail sheet may use to change a film's current rating.
RERATE_ACTIONS = frozenset(
    {"like", "dislike", "watchlist", "not_for_me", "meh", "superstar"}
)


@dataclass(frozen=True)
class EventRecord:
    event_id: str
    seq: int
    user_id: int
    movie_id: int
    action: str
    client_ts: datetime
    server_ts: datetime
    supersedes_event_id: str | None = None


@dataclass(frozen=True)
class ImpressionRecord:
    user_id: int
    movie_id: int
    shown_at: datetime


@dataclass(frozen=True)
class ItemState:
    user_id: int
    movie_id: int
    seen: str  # yes | no | unknown
    preference: str  # like | dislike | meh | not_for_me | none
    on_watchlist: bool
    superstar: bool  # a like with the star flag (preference is "like")
    skip_count: int
    last_skip_at: datetime | None
    last_shown_at: datetime | None
    action: str
    event_id: str
    updated_at: datetime


def is_resolved(state: ItemState) -> bool:
    """A resolved film is never shown again by /deck (skips may resurface)."""
    return state.action != "skip"


def _effective_events(events: list[EventRecord]) -> list[EventRecord]:
    """Events of one (user, movie) that survive undo and supersede resolution, in seq order."""
    ordered = sorted(events, key=lambda e: e.seq)
    # Undo events are never active, so an undo targeting an undo has no effect.
    undone = {
        e.supersedes_event_id
        for e in ordered
        if e.action == "undo" and e.supersedes_event_id is not None
    }
    active = [e for e in ordered if e.action != "undo" and e.event_id not in undone]
    superseded = {
        e.supersedes_event_id for e in active if e.supersedes_event_id is not None
    }
    return [e for e in active if e.event_id not in superseded]


def _replay(
    effective: list[EventRecord], last_shown_at: datetime | None
) -> ItemState | None:
    if not effective:
        return None
    seen = "unknown"
    preference = "none"
    on_watchlist = False
    superstar = False
    skip_count = 0
    last_skip_at: datetime | None = None
    for e in effective:
        if e.action in ("like", "watched_like"):
            seen, preference, on_watchlist, superstar = "yes", "like", False, False
        elif e.action in ("superstar", "watched_superstar"):
            seen, preference, on_watchlist, superstar = "yes", "like", False, True
        elif e.action in ("meh", "watched_meh"):
            seen, preference, on_watchlist, superstar = "yes", "meh", False, False
        elif e.action in ("dislike", "watched_dislike"):
            seen, preference, on_watchlist, superstar = "yes", "dislike", False, False
        elif e.action == "watchlist":
            seen, preference, on_watchlist, superstar = "no", "none", True, False
        elif e.action == "not_for_me":
            seen, preference, on_watchlist, superstar = "no", "not_for_me", False, False
        elif e.action == "skip":
            skip_count += 1
            last_skip_at = e.server_ts
        elif e.action == "watchlist_remove":
            on_watchlist = False
    last = effective[-1]
    return ItemState(
        user_id=last.user_id,
        movie_id=last.movie_id,
        seen=seen,
        preference=preference,
        on_watchlist=on_watchlist,
        superstar=superstar,
        skip_count=skip_count,
        last_skip_at=last_skip_at,
        last_shown_at=last_shown_at,
        action=last.action,
        event_id=last.event_id,
        updated_at=last.server_ts,
    )


def derive_states(
    events: Iterable[EventRecord],
    impressions: Iterable[ImpressionRecord] = (),
) -> dict[tuple[int, int], ItemState]:
    """Derive the current ItemState for every (user_id, movie_id) with effective events."""
    grouped: dict[tuple[int, int], list[EventRecord]] = {}
    for e in events:
        grouped.setdefault((e.user_id, e.movie_id), []).append(e)

    last_shown: dict[tuple[int, int], datetime] = {}
    for imp in impressions:
        key = (imp.user_id, imp.movie_id)
        if key not in last_shown or imp.shown_at > last_shown[key]:
            last_shown[key] = imp.shown_at

    states: dict[tuple[int, int], ItemState] = {}
    for key, group in grouped.items():
        state = _replay(_effective_events(group), last_shown.get(key))
        if state is not None:
            states[key] = state
    return states
