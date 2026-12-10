"""Engine/session helpers, Alembic upgrade and the rebuild of user_item_state from events."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, StaticPool, create_engine, delete, event, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from apps.api.models import Event, Impression, UserItemState
from apps.api.state import EventRecord, ImpressionRecord, derive_states

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _is_sqlite_file(url: str) -> bool:
    parsed = make_url(url)
    return (
        parsed.get_backend_name() == "sqlite"
        and bool(parsed.database)
        and parsed.database != ":memory:"
        and not str(parsed.database).startswith("file:")
    )


def ensure_sqlite_dir(url: str) -> None:
    """Create the parent directory of a file-based SQLite database if missing."""
    if _is_sqlite_file(url):
        Path(str(make_url(url).database)).parent.mkdir(parents=True, exist_ok=True)


def make_engine(url: str) -> Engine:
    ensure_sqlite_dir(url)
    kwargs: dict[str, Any] = {}
    if make_url(url).get_backend_name() == "sqlite":
        kwargs["connect_args"] = {"check_same_thread": False}
        if not _is_sqlite_file(url):
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def alembic_config(url: str | None = None) -> Config:
    cfg = Config(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    if url is not None:
        cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    # Do not let env.py reconfigure the host application's logging.
    cfg.attributes["configure_logger"] = False
    return cfg


def upgrade_db(url: str) -> None:
    """Run `alembic upgrade head` against `url`, creating the SQLite parent dir first."""
    ensure_sqlite_dir(url)
    command.upgrade(alembic_config(url), "head")


def rebuild_user_item_state(session: Session, user_id: int | None = None) -> int:
    """Delete and rebuild user_item_state rows from events (and impressions).

    Limited to one user when `user_id` is given. Flushes but does not commit.
    Returns the number of rows written.
    """
    event_stmt = select(Event)
    imp_stmt = select(Impression)
    del_stmt = delete(UserItemState)
    if user_id is not None:
        event_stmt = event_stmt.where(Event.user_id == user_id)
        imp_stmt = imp_stmt.where(Impression.user_id == user_id)
        del_stmt = del_stmt.where(UserItemState.user_id == user_id)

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
        for e in session.scalars(event_stmt)
    ]
    impressions = [
        ImpressionRecord(user_id=i.user_id, movie_id=i.movie_id, shown_at=i.shown_at)
        for i in session.scalars(imp_stmt)
    ]
    states = derive_states(events, impressions)

    session.execute(del_stmt)
    session.add_all(
        UserItemState(
            user_id=s.user_id,
            movie_id=s.movie_id,
            seen=s.seen,
            preference=s.preference,
            on_watchlist=s.on_watchlist,
            superstar=s.superstar,
            skip_count=s.skip_count,
            last_skip_at=s.last_skip_at,
            last_shown_at=s.last_shown_at,
            action=s.action,
            event_id=s.event_id,
            updated_at=s.updated_at,
        )
        for s in states.values()
    )
    session.flush()
    return len(states)
