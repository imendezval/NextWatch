"""FastAPI app factory: users, onboarding, deck, events, lists and watchlist endpoints."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.orm import Session

from apps.api import deck, onboarding
from apps.api.catalog import Catalog, load_catalog
from apps.api.db import make_engine, make_session_factory, upgrade_db
from apps.api.events import NOT_ON_WATCHLIST, UNKNOWN_MOVIE, ingest_events
from apps.api.models import Impression, User, UserItemState
from apps.api.schemas import (
    Counts,
    DeckCard,
    DeckResponse,
    EventBatch,
    EventIn,
    EventsResponse,
    GenreCount,
    Health,
    ListItem,
    ListResponse,
    OnboardingComplete,
    OnboardingResponse,
    RejectedEvent,
    StateOut,
    UserCreate,
    UserDetail,
    UserOut,
    WatchedRequest,
    WatchlistResult,
)
from apps.api.settings import Settings, get_settings, validate_deck_policy

STATIC_DIR = Path(__file__).resolve().parent / "static"

router = APIRouter()


# --- dependencies -----------------------------------------------------------------------------


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


def get_catalog(request: Request) -> Catalog:
    catalog: Catalog = request.app.state.catalog
    return catalog


def get_now(request: Request) -> datetime:
    now: datetime = request.app.state.clock()
    return now


def current_user(
    session: Annotated[Session, Depends(get_session)],
    x_user_id: Annotated[str | None, Header()] = None,
) -> User:
    if x_user_id is None:
        raise HTTPException(401, "missing X-User-Id header")
    try:
        user_id = int(x_user_id)
    except ValueError:
        raise HTTPException(401, "X-User-Id must be an integer") from None
    user = session.get(User, user_id)
    if user is None:
        raise HTTPException(404, "unknown user")
    return user


SessionDep = Annotated[Session, Depends(get_session)]
CatalogDep = Annotated[Catalog, Depends(get_catalog)]
NowDep = Annotated[datetime, Depends(get_now)]
UserDep = Annotated[User, Depends(current_user)]


# --- helpers ----------------------------------------------------------------------------------


def _onboarding_ids(request: Request) -> list[int]:
    ids: list[int] = request.app.state.onboarding_ids
    return ids


def _resolved_onboarding(
    session: Session, user_id: int, ids: Sequence[int]
) -> set[int]:
    """Onboarding films with any state row for this user (any action, including skip)."""
    return set(
        session.scalars(
            select(UserItemState.movie_id).where(
                UserItemState.user_id == user_id, UserItemState.movie_id.in_(ids)
            )
        )
    )


def _log_impressions(
    session: Session,
    user_id: int,
    shown: Sequence[tuple[int, float | None, str]],
    policy_version: str,
    now: datetime,
) -> list[str]:
    """One impressions row per shown (movie_id, score, source) card (position = index);
    returns their ids in order."""
    ids: list[str] = []
    for position, (movie_id, score, source) in enumerate(shown):
        impression_id = str(uuid.uuid4())
        session.add(
            Impression(
                impression_id=impression_id,
                user_id=user_id,
                movie_id=movie_id,
                shown_at=now,
                position=position,
                source=source,
                score=score,
                policy_version=policy_version,
            )
        )
        ids.append(impression_id)
        # Keep user_item_state equal to a full rebuild (last_shown_at = latest impression).
        row = session.get(UserItemState, (user_id, movie_id))
        if row is not None and (row.last_shown_at is None or row.last_shown_at < now):
            row.last_shown_at = now
    session.flush()
    return ids


# --- endpoints --------------------------------------------------------------------------------


@router.get("/health")
def health(request: Request, catalog: CatalogDep) -> Health:
    return Health(
        status="ok",
        catalog_size=len(catalog.ids),
        catalog_version=catalog.version,
        deck_policy=request.app.state.deck_policy,
    )


@router.post("/users")
def create_user(
    body: UserCreate, request: Request, session: SessionDep, now: NowDep
) -> UserOut:
    name_key = body.display_name.casefold()
    user = session.scalar(select(User).where(User.name_key == name_key))
    if user is None:
        user = User(
            display_name=body.display_name,
            name_key=name_key,
            created_at=now,
            onboarded_at=None,
        )
        session.add(user)
        try:
            session.commit()
        except IntegrityError:  # concurrent create of the same name
            session.rollback()
            user = session.scalar(select(User).where(User.name_key == name_key))
            assert user is not None
    return UserOut(
        user_id=user.user_id,
        display_name=user.display_name,
        onboarding_done=_onboarding_done(session, user, _onboarding_ids(request)),
    )


def _onboarding_done(session: Session, user: User, ids: Sequence[int]) -> bool:
    return user.onboarded_at is not None or len(
        _resolved_onboarding(session, user.user_id, ids)
    ) >= len(ids)


@router.get("/users/{user_id}")
def get_user(user_id: int, request: Request, session: SessionDep) -> UserDetail:
    user = session.get(User, user_id)
    if user is None:
        raise HTTPException(404, "unknown user")

    def count(condition: ColumnElement[bool]) -> int:
        stmt = (
            select(func.count())
            .select_from(UserItemState)
            .where(UserItemState.user_id == user_id, condition)
        )
        return session.scalar(stmt) or 0

    counts = Counts(
        liked=count(UserItemState.preference == "like"),
        disliked=count(UserItemState.preference == "dislike"),
        meh=count(UserItemState.preference == "meh"),
        superstar=count(UserItemState.superstar.is_(True)),
        watchlist=count(UserItemState.on_watchlist.is_(True)),
        rated=count(UserItemState.action != "skip"),
    )
    return UserDetail(
        user_id=user.user_id,
        display_name=user.display_name,
        onboarding_done=_onboarding_done(session, user, _onboarding_ids(request)),
        counts=counts,
    )


@router.get("/onboarding")
def get_onboarding(
    request: Request,
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    now: NowDep,
) -> OnboardingResponse:
    ids = _onboarding_ids(request)
    resolved = _resolved_onboarding(session, user.user_id, ids)
    if len(resolved) >= len(ids) and user.onboarded_at is None:
        user.onboarded_at = now

    pending = [m for m in ids if m not in resolved]
    impression_ids = _log_impressions(
        session,
        user.user_id,
        [(m, catalog.movies[m].vote_count, onboarding.SOURCE) for m in pending],
        onboarding.POLICY_VERSION,
        now,
    )
    cards = [
        DeckCard(**catalog.movies[m].card(), impression_id=imp)
        for m, imp in zip(pending, impression_ids, strict=True)
    ]

    liked_movies = session.scalars(
        select(UserItemState.movie_id).where(
            UserItemState.user_id == user.user_id,
            UserItemState.preference == "like",
            UserItemState.movie_id.in_(ids),
        )
    )
    genre_counts = Counter(
        genre for m in liked_movies for genre in catalog.movies[m].card()["genres"]
    )
    liked_genres = [
        GenreCount(genre=g, count=c)
        for g, c in sorted(genre_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    response = OnboardingResponse(
        total=len(ids),
        resolved=len(resolved),
        done=user.onboarded_at is not None or len(resolved) >= len(ids),
        cards=cards,
        liked_genres=liked_genres,
    )
    session.commit()
    return response


@router.post("/onboarding/complete")
def complete_onboarding(
    session: SessionDep, user: UserDep, now: NowDep
) -> OnboardingComplete:
    if user.onboarded_at is None:
        user.onboarded_at = now
        session.commit()
    return OnboardingComplete(onboarding_done=True)


@router.get("/deck")
def get_deck(
    request: Request,
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    now: NowDep,
    n: Annotated[int, Query(ge=1, le=50)] = 20,
    exclude: str = "",
) -> DeckResponse:
    try:
        excluded = {int(part) for part in exclude.split(",") if part.strip()}
    except ValueError:
        raise HTTPException(
            422, "exclude must be a comma-separated list of ids"
        ) from None
    settings: Settings = request.app.state.settings
    states = {
        row.movie_id: row
        for row in session.scalars(
            select(UserItemState).where(UserItemState.user_id == user.user_id)
        )
    }
    engine: deck.DeckEngine | None = request.app.state.deck_engine
    shown: list[tuple[int, float | None, str]]
    if engine is None:
        shown = [
            (m, score, deck.SOURCE)
            for m, score in deck.select_deck(
                catalog.ids,
                states,
                user.user_id,
                n,
                now,
                exclude=excluded,
                resurface_days=settings.skip_resurface_days,
                max_resurfaces=settings.skip_max_resurfaces,
            )
        ]
        policy_version = deck.POLICY_VERSION
    else:
        user_state = deck.to_user_state(
            user.user_id,
            engine.catalog_ids,
            states,
            now,
            excluded,
            settings.skip_resurface_days,
            settings.skip_max_resurfaces,
            engine.seed,
        )
        shown = [
            (c.movie_id, c.score, c.source)
            for c in engine.policy.next_cards(user_state, n)
        ]
        policy_version = engine.policy.name
    impression_ids = _log_impressions(session, user.user_id, shown, policy_version, now)
    cards = [
        DeckCard(**catalog.movies[m].card(), impression_id=imp)
        for (m, _, _), imp in zip(shown, impression_ids, strict=True)
    ]
    session.commit()
    return DeckResponse(cards=cards)


@router.post("/events")
def post_events(
    body: EventBatch,
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    now: NowDep,
) -> EventsResponse:
    result = ingest_events(session, user.user_id, body.events, catalog, now)
    session.commit()
    return EventsResponse(
        accepted=result.accepted,
        duplicates=result.duplicates,
        rejected=[RejectedEvent(event_id=i, reason=r) for i, r in result.rejected],
    )


@router.get("/lists")
def get_lists(
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    kind: Literal["liked", "disliked", "meh", "superstar", "watchlist"],
    q: str = "",
) -> ListResponse:
    condition = {
        "liked": UserItemState.preference == "like",
        "disliked": UserItemState.preference == "dislike",
        "meh": UserItemState.preference == "meh",
        "superstar": UserItemState.superstar.is_(True),
        "watchlist": UserItemState.on_watchlist.is_(True),
    }[kind]
    rows = session.scalars(
        select(UserItemState)
        .where(UserItemState.user_id == user.user_id, condition)
        .order_by(UserItemState.updated_at.desc(), UserItemState.movie_id)
    )
    needle = q.strip().casefold()
    items: list[ListItem] = []
    for row in rows:
        movie = catalog.movies.get(row.movie_id)
        if movie is None or needle not in movie.title.casefold():
            continue
        items.append(ListItem(**movie.card(), state=StateOut.model_validate(row)))
    return ListResponse(items=items)


def _watchlist_event(
    session: Session,
    user: User,
    catalog: Catalog,
    now: datetime,
    movie_id: int,
    action: str,
    event_id: str | None,
) -> WatchlistResult:
    """Create one watchlist-resolving event through the same path as POST /events."""
    event_id = event_id or str(uuid.uuid4())
    event = EventIn(event_id=event_id, movie_id=movie_id, action=action, client_ts=now)
    result = ingest_events(session, user.user_id, [event], catalog, now)
    if result.rejected:
        reason = result.rejected[0][1]
        if reason == UNKNOWN_MOVIE:
            raise HTTPException(404, "movie not in catalog")
        if reason == NOT_ON_WATCHLIST:
            raise HTTPException(409, "film is not on the watchlist")
        raise HTTPException(422, reason)
    session.commit()
    row = session.get(UserItemState, (user.user_id, movie_id))
    return WatchlistResult(
        event_id=event_id, state=StateOut.model_validate(row) if row else None
    )


@router.post("/watchlist/{movie_id}/watched")
def watchlist_watched(
    movie_id: int,
    body: WatchedRequest,
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    now: NowDep,
) -> WatchlistResult:
    return _watchlist_event(
        session, user, catalog, now, movie_id, body.action, body.event_id
    )


@router.delete("/watchlist/{movie_id}")
def watchlist_remove(
    movie_id: int,
    session: SessionDep,
    catalog: CatalogDep,
    user: UserDep,
    now: NowDep,
    event_id: str | None = Query(default=None, min_length=1, max_length=100),
) -> WatchlistResult:
    return _watchlist_event(
        session, user, catalog, now, movie_id, "watchlist_remove", event_id
    )


# --- app factory ------------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def create_app(
    settings: Settings | None = None, clock: Callable[[], datetime] | None = None
) -> FastAPI:
    settings = settings or get_settings()
    curated_dir = Path(settings.curated_dir)
    if not (curated_dir / "catalog.parquet").exists():
        raise RuntimeError(
            f"Curated catalog not found in {curated_dir}/. Restore data/curated/ first "
            "(see the README), or set NEXTWATCH_CURATED_DIR."
        )
    validate_deck_policy(settings.deck_policy)
    upgrade_db(settings.db_url)
    catalog = load_catalog(curated_dir)
    deck_engine = (
        deck.load_deck_engine(settings, curated_dir, catalog.ids)
        if settings.deck_policy == "deck-v1"
        else None
    )
    engine = make_engine(settings.db_url)

    app = FastAPI(title="NextWatch")
    app.state.settings = settings
    app.state.clock = clock or _utc_now
    app.state.catalog = catalog
    app.state.deck_engine = deck_engine
    app.state.deck_policy = (
        deck_engine.policy.name if deck_engine else deck.POLICY_VERSION
    )
    app.state.onboarding_ids = onboarding.select_onboarding(catalog)
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    app.include_router(router)

    index = STATIC_DIR / "index.html"
    if index.is_file():

        @app.get("/", include_in_schema=False)
        def index_page() -> FileResponse:
            return FileResponse(index)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
