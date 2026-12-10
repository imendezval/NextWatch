"""Event ingestion: validate, store, and keep user_item_state equal to a full rebuild."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from apps.api.catalog import Catalog
from apps.api.models import Event, Impression, UserItemState
from apps.api.schemas import EventIn
from apps.api.state import (
    ACTIONS,
    RERATE_ACTIONS,
    EventRecord,
    ImpressionRecord,
    derive_states,
)

# Rejection reasons (stable strings the UI and tests rely on).
UNKNOWN_ACTION = "unknown_action"
UNKNOWN_MOVIE = "unknown_movie"
BAD_IMPRESSION = "bad_impression"
UNDO_REQUIRES_SUPERSEDES = "undo_requires_supersedes"
SUPERSEDES_NOT_FOUND = "supersedes_not_found"
SUPERSEDES_IS_UNDO = "supersedes_is_undo"
SUPERSEDES_MOVIE_MISMATCH = "supersedes_movie_mismatch"
NOT_ON_WATCHLIST = "not_on_watchlist"
SUPERSEDES_NOT_ALLOWED = "supersedes_not_allowed"

NEEDS_WATCHLIST = frozenset(
    {
        "watched_like",
        "watched_dislike",
        "watched_meh",
        "watched_superstar",
        "watchlist_remove",
    }
)


@dataclass
class IngestResult:
    accepted: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)


def refresh_state(
    session: Session, user_id: int, movie_id: int
) -> UserItemState | None:
    """Recompute one (user, movie) state from its events and impressions; upsert or delete the row."""
    events = [
        EventRecord(
            event_id=e.event_id,
            seq=e.seq,
            user_id=e.user_id,
            movie_id=e.movie_id,
            action=e.action,
            client_ts=e.client_ts,
            server_ts=e.server_ts,
            supersedes_event_id=e.supersedes_event_id,
        )
        for e in session.scalars(
            select(Event).where(Event.user_id == user_id, Event.movie_id == movie_id)
        )
    ]
    impressions = [
        ImpressionRecord(user_id=i.user_id, movie_id=i.movie_id, shown_at=i.shown_at)
        for i in session.scalars(
            select(Impression).where(
                Impression.user_id == user_id, Impression.movie_id == movie_id
            )
        )
    ]
    state = derive_states(events, impressions).get((user_id, movie_id))
    row = session.get(UserItemState, (user_id, movie_id))
    if state is None:
        if row is not None:
            session.delete(row)
            session.flush()
        return None
    if row is None:
        row = UserItemState(user_id=user_id, movie_id=movie_id)
        session.add(row)
    row.seen = state.seen
    row.preference = state.preference
    row.on_watchlist = state.on_watchlist
    row.superstar = state.superstar
    row.skip_count = state.skip_count
    row.last_skip_at = state.last_skip_at
    row.last_shown_at = state.last_shown_at
    row.action = state.action
    row.event_id = state.event_id
    row.updated_at = state.updated_at
    session.flush()
    return row


def _rejection(
    session: Session, user_id: int, ev: EventIn, catalog: Catalog
) -> str | None:
    """Reason this (non-duplicate) event must be rejected, or None."""
    if ev.action not in ACTIONS:
        return UNKNOWN_ACTION
    if ev.movie_id not in catalog.movies:
        return UNKNOWN_MOVIE
    if ev.impression_id is not None:
        imp = session.get(Impression, ev.impression_id)
        if imp is None or imp.user_id != user_id or imp.movie_id != ev.movie_id:
            return BAD_IMPRESSION
    if ev.action == "undo" and ev.supersedes_event_id is None:
        return UNDO_REQUIRES_SUPERSEDES
    if (
        ev.supersedes_event_id is not None
        and ev.action != "undo"
        and ev.action not in RERATE_ACTIONS
    ):
        return SUPERSEDES_NOT_ALLOWED
    if ev.supersedes_event_id is not None:
        target = session.scalar(
            select(Event).where(Event.event_id == ev.supersedes_event_id)
        )
        if target is None or target.user_id != user_id:
            return SUPERSEDES_NOT_FOUND
        if target.action == "undo":
            return SUPERSEDES_IS_UNDO
        if target.movie_id != ev.movie_id:
            return SUPERSEDES_MOVIE_MISMATCH
    if ev.action in NEEDS_WATCHLIST:
        row = session.get(UserItemState, (user_id, ev.movie_id))
        if row is None or not row.on_watchlist:
            return NOT_ON_WATCHLIST
    return None


def ingest_events(
    session: Session,
    user_id: int,
    events: list[EventIn],
    catalog: Catalog,
    now: datetime,
) -> IngestResult:
    """Process a batch in order. Flushes but does not commit; the caller commits."""
    result = IngestResult()
    for ev in events:
        if (
            session.scalar(select(Event.seq).where(Event.event_id == ev.event_id))
            is not None
        ):
            result.duplicates.append(ev.event_id)
            continue
        reason = _rejection(session, user_id, ev, catalog)
        if reason is not None:
            result.rejected.append((ev.event_id, reason))
            continue
        client_ts = ev.client_ts
        if client_ts.tzinfo is None:
            client_ts = client_ts.replace(tzinfo=UTC)
        try:
            with session.begin_nested():
                session.add(
                    Event(
                        event_id=ev.event_id,
                        impression_id=ev.impression_id,
                        user_id=user_id,
                        movie_id=ev.movie_id,
                        action=ev.action,
                        client_ts=client_ts,
                        server_ts=now,
                        supersedes_event_id=ev.supersedes_event_id,
                    )
                )
        except IntegrityError:  # lost a race with a concurrent insert of the same id
            result.duplicates.append(ev.event_id)
            continue
        refresh_state(session, user_id, ev.movie_id)
        result.accepted.append(ev.event_id)
    return result
