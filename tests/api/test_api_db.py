from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from apps.api.db import (
    alembic_config,
    make_engine,
    make_session_factory,
    rebuild_user_item_state,
    upgrade_db,
)
from apps.api.models import Base, Event, Impression, User, UserItemState
from apps.api.state import EventRecord, ImpressionRecord, ItemState, derive_states

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
TABLES = {"users", "impressions", "events", "user_item_state", "user_profiles"}


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'nested' / 'nw.db'}"


@pytest.fixture
def session(db_url: str) -> Iterator[Session]:
    upgrade_db(db_url)
    engine = make_engine(db_url)
    with make_session_factory(engine)() as s:
        yield s
    engine.dispose()


def table_names(url: str) -> set[str]:
    engine = make_engine(url)
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_upgrade_creates_tables_from_empty(db_url: str) -> None:
    assert not Path(db_url.removeprefix("sqlite:///")).parent.exists()
    upgrade_db(db_url)
    assert table_names(db_url) == TABLES | {"alembic_version"}
    upgrade_db(db_url)  # idempotent


def test_downgrade_drops_tables(db_url: str) -> None:
    upgrade_db(db_url)
    command.downgrade(alembic_config(db_url), "base")
    assert table_names(db_url) <= {"alembic_version"}


def test_models_and_migration_do_not_drift(db_url: str) -> None:
    upgrade_db(db_url)
    engine = make_engine(db_url)
    try:
        with engine.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"compare_type": True})
            assert compare_metadata(ctx, Base.metadata) == []
    finally:
        engine.dispose()


def test_aware_datetimes_round_trip_as_utc(session: Session) -> None:
    plus2 = timezone(timedelta(hours=2))
    created = datetime(2026, 3, 1, 14, 0, tzinfo=plus2)
    session.add(User(display_name="A", name_key="a", created_at=created))
    session.commit()
    session.expire_all()
    user = session.scalars(select(User)).one()
    assert user.created_at == created
    assert user.created_at.tzinfo is not None
    assert user.created_at.utcoffset() == timedelta(0)
    assert user.created_at.hour == 12
    assert user.onboarded_at is None


def test_naive_datetime_rejected(session: Session) -> None:
    session.add(User(display_name="A", name_key="a", created_at=datetime(2026, 1, 1)))
    with pytest.raises(Exception, match="naive datetime"):
        session.flush()


def test_event_id_unique(session: Session) -> None:
    session.add(User(display_name="A", name_key="a", created_at=T0))
    session.flush()
    for _ in range(2):
        session.add(
            Event(
                event_id="same",
                user_id=1,
                movie_id=5,
                action="like",
                client_ts=T0,
                server_ts=T0,
            )
        )
    with pytest.raises(IntegrityError):
        session.flush()


def test_name_key_unique(session: Session) -> None:
    session.add(User(display_name="A", name_key="a", created_at=T0))
    session.add(User(display_name="a", name_key="a", created_at=T0))
    with pytest.raises(IntegrityError):
        session.flush()


def _seed(session: Session) -> None:
    session.add_all(
        [
            User(display_name="A", name_key="a", created_at=T0),
            User(display_name="B", name_key="b", created_at=T0),
        ]
    )
    session.flush()
    session.add_all(
        [
            Impression(
                impression_id="i1",
                user_id=1,
                movie_id=10,
                shown_at=T0,
                position=0,
                source="random",
                score=0.5,
                policy_version="random-v0",
            ),
            Impression(
                impression_id="i2",
                user_id=1,
                movie_id=10,
                shown_at=T0 + timedelta(days=2),
                position=1,
                source="random",
                score=None,
                policy_version="random-v0",
            ),
        ]
    )
    session.flush()

    def add(
        seq_minutes: int,
        event_id: str,
        uid: int,
        mid: int,
        action: str,
        sup: str | None = None,
    ):
        session.add(
            Event(
                event_id=event_id,
                user_id=uid,
                movie_id=mid,
                action=action,
                client_ts=T0 + timedelta(minutes=seq_minutes),
                server_ts=T0 + timedelta(minutes=seq_minutes),
                supersedes_event_id=sup,
                impression_id="i1" if event_id == "e1" else None,
            )
        )

    add(1, "e1", 1, 10, "skip")
    add(2, "e2", 1, 10, "like")
    add(3, "e3", 1, 10, "undo", "e2")
    add(4, "e4", 1, 11, "watchlist")
    add(5, "e5", 1, 11, "watched_like")
    add(6, "e6", 2, 10, "dislike")
    add(7, "e7", 2, 12, "like")
    add(8, "e8", 2, 12, "undo", "e7")
    session.commit()


def _expected(session: Session) -> dict[tuple[int, int], ItemState]:
    events = [
        EventRecord(
            e.event_id,
            e.seq,
            e.user_id,
            e.movie_id,
            e.action,
            e.client_ts,
            e.server_ts,
            e.supersedes_event_id,
        )
        for e in session.scalars(select(Event))
    ]
    imps = [
        ImpressionRecord(i.user_id, i.movie_id, i.shown_at)
        for i in session.scalars(select(Impression))
    ]
    return dict(derive_states(events, imps))


def _rows(session: Session) -> dict[tuple[int, int], tuple[object, ...]]:
    return {
        (r.user_id, r.movie_id): (
            r.seen,
            r.preference,
            r.on_watchlist,
            r.superstar,
            r.skip_count,
            r.last_skip_at,
            r.last_shown_at,
            r.action,
            r.event_id,
            r.updated_at,
        )
        for r in session.scalars(select(UserItemState))
    }


def test_rebuild_matches_derive_states_and_is_idempotent(session: Session) -> None:
    _seed(session)
    expected = _expected(session)
    assert len(expected) == 3  # (1,10) skip, (1,11) watched_like, (2,10) dislike

    # Stale junk row that rebuild must remove.
    session.add(
        UserItemState(
            user_id=2,
            movie_id=999,
            seen="yes",
            preference="like",
            on_watchlist=False,
            skip_count=0,
            action="like",
            event_id="stale",
            updated_at=T0,
        )
    )
    session.commit()

    assert rebuild_user_item_state(session) == 3
    session.commit()
    first = _rows(session)
    assert set(first) == set(expected)
    for key, st in expected.items():
        assert first[key] == (
            st.seen,
            st.preference,
            st.on_watchlist,
            st.superstar,
            st.skip_count,
            st.last_skip_at,
            st.last_shown_at,
            st.action,
            st.event_id,
            st.updated_at,
        )
    assert first[(1, 10)][4] == 1
    assert first[(1, 10)][6] == T0 + timedelta(days=2)  # last_shown_at = max impression

    assert rebuild_user_item_state(session) == 3
    session.commit()
    assert _rows(session) == first


def test_rebuild_single_user_only_touches_that_user(session: Session) -> None:
    _seed(session)
    rebuild_user_item_state(session)
    session.commit()
    before = _rows(session)
    session.query(UserItemState).delete()
    session.commit()
    assert rebuild_user_item_state(session, user_id=2) == 1
    session.commit()
    assert set(_rows(session)) == {(2, 10)}
    assert _rows(session)[(2, 10)] == before[(2, 10)]


def _insert_0001_rows(url: str) -> None:
    """Rows as a real 0001 database holds them (no superstar column yet)."""
    engine = make_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO users (user_id, display_name, name_key, created_at)"
                    " VALUES (1, 'Alice', 'alice', '2026-01-01 12:00:00')"
                )
            )
            for movie_id, pref, seen in ((10, "like", "yes"), (11, "none", "no")):
                conn.execute(
                    text(
                        "INSERT INTO user_item_state (user_id, movie_id, seen, preference,"
                        " on_watchlist, skip_count, action, event_id, updated_at)"
                        " VALUES (1, :m, :seen, :pref, :wl, 0, :act, :eid,"
                        " '2026-01-02 12:00:00')"
                    ),
                    {
                        "m": movie_id,
                        "seen": seen,
                        "pref": pref,
                        "wl": movie_id == 11,
                        "act": "like" if movie_id == 10 else "watchlist",
                        "eid": f"e{movie_id}",
                    },
                )
    finally:
        engine.dispose()


def test_0002_adds_superstar_and_keeps_existing_rows(db_url: str) -> None:
    Path(db_url.removeprefix("sqlite:///")).parent.mkdir(parents=True)
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "0001")
    assert "superstar" not in {
        c["name"] for c in inspect(make_engine(db_url)).get_columns("user_item_state")
    }
    _insert_0001_rows(db_url)

    upgrade_db(db_url)  # to head
    engine = make_engine(db_url)
    try:
        column = next(
            c
            for c in inspect(engine).get_columns("user_item_state")
            if c["name"] == "superstar"
        )
        assert column["nullable"] is False
        with make_session_factory(engine)() as s:
            rows = {r.movie_id: r for r in s.scalars(select(UserItemState))}
            assert set(rows) == {10, 11}
            assert [rows[m].superstar for m in (10, 11)] == [False, False]
            assert (rows[10].preference, rows[10].action) == ("like", "like")
            assert rows[11].on_watchlist is True
            # New writes work and persist the flag.
            rows[10].superstar = True
            s.commit()
            s.expire_all()
            assert s.get(UserItemState, (1, 10)).superstar is True  # type: ignore[union-attr]
        # And the schema still matches the models after the batch table rebuild.
        with engine.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"compare_type": True})
            assert compare_metadata(ctx, Base.metadata) == []
    finally:
        engine.dispose()


def test_0002_downgrade_drops_superstar_and_keeps_rows(db_url: str) -> None:
    Path(db_url.removeprefix("sqlite:///")).parent.mkdir(parents=True)
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "0001")
    _insert_0001_rows(db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0001")
    engine = make_engine(db_url)
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("user_item_state")}
        assert "superstar" not in cols
        with engine.connect() as conn:
            n = conn.execute(text("SELECT count(*) FROM user_item_state")).scalar()
        assert n == 2
    finally:
        engine.dispose()
    command.upgrade(cfg, "head")  # and back up again
