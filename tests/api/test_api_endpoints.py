"""TestClient tests for the HTTP API (M4.2): every endpoint, event semantics and rebuild equality."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

import apps.api.main as main_module
from apps.api import deck, onboarding
from apps.api.catalog import Catalog
from apps.api.db import make_engine, make_session_factory, rebuild_user_item_state
from apps.api.main import create_app
from apps.api.models import Event, Impression, User, UserItemState
from apps.api.settings import Settings
from apps.recsys.policy import Action

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
DAY = timedelta(days=1)

Headers = dict[str, str]


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


# --- fixtures and helpers ---------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path, curated_dir: Path) -> Settings:
    # These tests cover the Phase 4 random deck; deck-v1 is tested in test_api_deck_policy.py.
    return Settings(
        db_url=f"sqlite:///{tmp_path / 'app' / 'nw.db'}",
        curated_dir=str(curated_dir),
        deck_policy="random-v0",
    )


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def client(settings: Settings, clock: Clock) -> TestClient:
    return TestClient(create_app(settings, clock))


@pytest.fixture
def session(settings: Settings, client: TestClient) -> Session:
    return make_session_factory(make_engine(settings.db_url))()


@pytest.fixture
def alice(client: TestClient) -> Headers:
    return new_user(client, "Alice")


@pytest.fixture
def bob(client: TestClient) -> Headers:
    return new_user(client, "Bob")


def new_user(client: TestClient, name: str) -> Headers:
    r = client.post("/users", json={"display_name": name})
    assert r.status_code == 200, r.text
    return {"X-User-Id": str(r.json()["user_id"])}


def ev(
    movie_id: int, action: str, event_id: str | None = None, **extra: Any
) -> dict[str, Any]:
    return {
        "event_id": event_id or str(uuid.uuid4()),
        "movie_id": movie_id,
        "action": action,
        "client_ts": T0.isoformat(),
        **extra,
    }


def post(client: TestClient, h: Headers, *events: dict[str, Any]) -> dict[str, Any]:
    r = client.post("/events", json={"events": list(events)}, headers=h)
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def send(
    client: TestClient, h: Headers, movie_id: int, action: str, **extra: Any
) -> str:
    """Post one event that must be accepted; returns its event_id."""
    e = ev(movie_id, action, **extra)
    body = post(client, h, e)
    assert body["accepted"] == [e["event_id"]], body
    return str(e["event_id"])


def reasons(body: dict[str, Any]) -> list[str]:
    return [r["reason"] for r in body["rejected"]]


def list_ids(client: TestClient, h: Headers, kind: str, q: str = "") -> list[int]:
    r = client.get("/lists", params={"kind": kind, "q": q}, headers=h)
    assert r.status_code == 200, r.text
    return [i["movie_id"] for i in r.json()["items"]]


def eligible_ids(client: TestClient, h: Headers) -> set[int]:
    """Every film /deck can currently serve, collected page by page with `exclude`."""
    seen: set[int] = set()
    while True:
        r = client.get(
            "/deck", params={"n": 50, "exclude": ",".join(map(str, seen))}, headers=h
        )
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        if not cards:
            return seen
        seen.update(c["movie_id"] for c in cards)


def state_row(session: Session, user_id: int, movie_id: int) -> UserItemState | None:
    session.expire_all()
    return session.get(UserItemState, (user_id, movie_id))


def uid(h: Headers) -> int:
    return int(h["X-User-Id"])


def snapshot(session: Session) -> list[tuple[Any, ...]]:
    session.expire_all()
    rows = session.scalars(
        select(UserItemState).order_by(UserItemState.user_id, UserItemState.movie_id)
    )
    return [
        (
            r.user_id,
            r.movie_id,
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
        for r in rows
    ]


# --- health, users, identity ------------------------------------------------------------------


def test_health(client: TestClient, catalog: Catalog) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "catalog_size": len(catalog.ids),
        "catalog_version": catalog.version,
        "deck_policy": "random-v0",
    }


def test_missing_catalog_is_a_clear_error(tmp_path: Path, settings: Settings) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    bad = Settings(db_url=settings.db_url, curated_dir=str(empty))
    with pytest.raises(RuntimeError, match=r"Restore data/curated/"):
        create_app(bad)


def test_create_user_get_or_create_trims_and_ignores_case(client: TestClient) -> None:
    first = client.post("/users", json={"display_name": "  Ana María  "})
    assert first.status_code == 200
    body = first.json()
    assert body["display_name"] == "Ana María"
    assert body["onboarding_done"] is False
    for variant in ("ana maría", "ANA MARÍA", "\tAna María "):
        again = client.post("/users", json={"display_name": variant})
        assert again.json() == body
    other = client.post("/users", json={"display_name": "Zed"}).json()
    assert other["user_id"] != body["user_id"]


@pytest.mark.parametrize("name", ["", "   ", "x" * 31])
def test_create_user_validation(client: TestClient, name: str) -> None:
    assert client.post("/users", json={"display_name": name}).status_code == 422
    assert client.post("/users", json={}).status_code == 422


def test_create_user_accepts_30_chars(client: TestClient) -> None:
    assert client.post("/users", json={"display_name": "x" * 30}).status_code == 200


def test_get_user_and_counts(client: TestClient, alice: Headers) -> None:
    r = client.get(f"/users/{uid(alice)}")
    assert r.status_code == 200
    assert r.json() == {
        "user_id": uid(alice),
        "display_name": "Alice",
        "onboarding_done": False,
        "counts": {
            "liked": 0,
            "disliked": 0,
            "meh": 0,
            "superstar": 0,
            "watchlist": 0,
            "rated": 0,
        },
    }
    ids = eligible_ids(client, alice)
    a, b, c, d, e, f = sorted(ids)[:6]
    send(client, alice, a, "like")
    send(client, alice, b, "like")
    send(client, alice, c, "dislike")
    send(client, alice, d, "watchlist")
    send(client, alice, e, "not_for_me")
    send(client, alice, f, "skip")
    counts = client.get(f"/users/{uid(alice)}").json()["counts"]
    # skip is not "rated"; not_for_me is.
    assert counts == {
        "liked": 2,
        "disliked": 1,
        "meh": 0,
        "superstar": 0,
        "watchlist": 1,
        "rated": 5,
    }


def test_get_user_unknown_404(client: TestClient) -> None:
    assert client.get("/users/999").status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/onboarding"),
        ("POST", "/onboarding/complete"),
        ("GET", "/deck"),
        ("POST", "/events"),
        ("GET", "/lists?kind=liked"),
        ("POST", "/watchlist/1000/watched"),
        ("DELETE", "/watchlist/1000"),
    ],
)
def test_identity_header_required(client: TestClient, method: str, path: str) -> None:
    body: dict[str, Any] = {"events": []} if path == "/events" else {"liked": True}
    kwargs: dict[str, Any] = {"json": body} if method == "POST" else {}
    assert client.request(method, path, **kwargs).status_code == 401
    bad = {"X-User-Id": "abc"}
    assert client.request(method, path, headers=bad, **kwargs).status_code == 401
    ghost = {"X-User-Id": "424242"}
    assert client.request(method, path, headers=ghost, **kwargs).status_code == 404


# --- deck -------------------------------------------------------------------------------------


def test_deck_default_and_n_bounds(client: TestClient, alice: Headers) -> None:
    r = client.get("/deck", headers=alice)
    assert r.status_code == 200
    cards = r.json()["cards"]
    assert len(cards) == 20
    assert set(cards[0]) == {
        "movie_id",
        "title",
        "year",
        "runtime",
        "genres",
        "director",
        "overview",
        "cast",
        "poster_url",
        "impression_id",
    }
    assert len(client.get("/deck?n=1", headers=alice).json()["cards"]) == 1
    assert len(client.get("/deck?n=50", headers=alice).json()["cards"]) == 50
    for bad in ("0", "51", "abc", "-1"):
        assert client.get(f"/deck?n={bad}", headers=alice).status_code == 422


def test_deck_is_fixed_per_user_and_differs_between_users(
    client: TestClient, alice: Headers, bob: Headers
) -> None:
    def ids(h: Headers) -> list[int]:
        return [
            c["movie_id"] for c in client.get("/deck?n=20", headers=h).json()["cards"]
        ]

    assert ids(alice) == ids(alice)
    assert ids(alice) != ids(bob)


def test_deck_exclude(client: TestClient, alice: Headers) -> None:
    first = [
        c["movie_id"] for c in client.get("/deck?n=5", headers=alice).json()["cards"]
    ]
    skip_two = ",".join(map(str, first[:2]))
    second = [
        c["movie_id"]
        for c in client.get(f"/deck?n=5&exclude={skip_two}", headers=alice).json()[
            "cards"
        ]
    ]
    assert not set(second) & set(first[:2])
    assert second[:3] == first[2:5]
    # Whitespace and empty parts are tolerated; non-integers are a 422.
    assert client.get("/deck?exclude=1, 2,,3", headers=alice).status_code == 200
    assert client.get("/deck?exclude=1,x", headers=alice).status_code == 422


def test_deck_logs_impressions(
    client: TestClient,
    session: Session,
    clock: Clock,
    catalog: Catalog,
    alice: Headers,
) -> None:
    clock.advance(DAY)
    cards = client.get("/deck?n=5", headers=alice).json()["cards"]
    rows = list(
        session.scalars(
            select(Impression)
            .where(Impression.user_id == uid(alice))
            .order_by(Impression.position)
        )
    )
    expected = deck.select_deck(catalog.ids, {}, uid(alice), 5, clock.now)
    assert [r.impression_id for r in rows] == [c["impression_id"] for c in cards]
    assert [r.movie_id for r in rows] == [m for m, _ in expected]
    assert [r.score for r in rows] == [s for _, s in expected]
    assert [r.position for r in rows] == [0, 1, 2, 3, 4]
    assert {(r.source, r.policy_version, r.shown_at) for r in rows} == {
        ("random", "random-v0", clock.now)
    }
    assert len({r.impression_id for r in rows}) == 5


def test_deck_impression_updates_last_shown_on_existing_state(
    client: TestClient, session: Session, clock: Clock, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "skip")
    clock.advance(31 * DAY)
    shown = [
        c["movie_id"] for c in client.get("/deck?n=50", headers=alice).json()["cards"]
    ]
    assert movie in shown
    row = state_row(session, uid(alice), movie)
    assert row is not None and row.last_shown_at == clock.now


def test_event_may_reference_deck_impression(
    client: TestClient, alice: Headers
) -> None:
    card = client.get("/deck?n=1", headers=alice).json()["cards"][0]
    body = post(
        client,
        alice,
        ev(card["movie_id"], "like", impression_id=card["impression_id"]),
    )
    assert len(body["accepted"]) == 1


# --- onboarding -------------------------------------------------------------------------------


def test_onboarding_cards_and_impressions(
    client: TestClient,
    session: Session,
    catalog: Catalog,
    alice: Headers,
) -> None:
    r = client.get("/onboarding", headers=alice)
    assert r.status_code == 200
    body = r.json()
    assert (body["total"], body["resolved"], body["done"]) == (30, 0, False)
    assert body["liked_genres"] == []
    cards = body["cards"]
    assert [c["movie_id"] for c in cards] == onboarding.select_onboarding(catalog)
    rows = list(
        session.scalars(
            select(Impression)
            .where(Impression.user_id == uid(alice))
            .order_by(Impression.position)
        )
    )
    assert [r.impression_id for r in rows] == [c["impression_id"] for c in cards]
    assert [r.position for r in rows] == list(range(30))
    assert [r.score for r in rows] == [
        catalog.movies[r.movie_id].vote_count for r in rows
    ]
    assert {(r.source, r.policy_version) for r in rows} == {
        ("onboarding", "onboard-v0")
    }
    # A second call logs a fresh impression for every card.
    again = client.get("/onboarding", headers=alice).json()["cards"]
    assert {c["impression_id"] for c in again}.isdisjoint(
        c["impression_id"] for c in cards
    )


def test_onboarding_resume_and_reload(
    client: TestClient, settings: Settings, clock: Clock, alice: Headers
) -> None:
    first = client.get("/onboarding", headers=alice).json()["cards"]
    ids = [c["movie_id"] for c in first]
    for movie in ids[:3]:
        send(client, alice, movie, "like")
    send(client, alice, ids[3], "dislike")
    send(
        client, alice, ids[4], "skip"
    )  # any state row, including skip, counts as resolved
    body = client.get("/onboarding", headers=alice).json()
    assert (body["total"], body["resolved"], body["done"]) == (30, 5, False)
    assert [c["movie_id"] for c in body["cards"]] == ids[5:]
    assert len(body["cards"]) == 25

    reloaded = TestClient(create_app(settings, clock))
    again = reloaded.get("/onboarding", headers=alice).json()
    assert [c["movie_id"] for c in again["cards"]] == ids[5:]


def test_onboarding_liked_genres(
    client: TestClient, catalog: Catalog, alice: Headers
) -> None:
    cards = client.get("/onboarding", headers=alice).json()["cards"]
    liked = cards[:6]
    for c in liked:
        send(client, alice, c["movie_id"], "like")
    send(client, alice, cards[6]["movie_id"], "dislike")
    expected: dict[str, int] = {}
    for c in liked:
        for g in c["genres"]:
            expected[g] = expected.get(g, 0) + 1
    ordered = sorted(expected.items(), key=lambda kv: (-kv[1], kv[0]))
    got = client.get("/onboarding", headers=alice).json()["liked_genres"]
    assert [(g["genre"], g["count"]) for g in got] == ordered


def test_onboarding_done_when_all_resolved(
    client: TestClient, session: Session, alice: Headers
) -> None:
    ids = [
        c["movie_id"] for c in client.get("/onboarding", headers=alice).json()["cards"]
    ]
    for movie in ids:
        send(client, alice, movie, "like")
    # Resolving via /events alone already reports done for the user object.
    assert client.get(f"/users/{uid(alice)}").json()["onboarding_done"] is True
    body = client.get("/onboarding", headers=alice).json()
    assert (body["resolved"], body["done"], body["cards"]) == (30, True, [])
    session.expire_all()
    user = session.get(User, uid(alice))
    assert user is not None and user.onboarded_at is not None


def test_onboarding_undo_makes_film_unresolved_again(
    client: TestClient, alice: Headers
) -> None:
    ids = [
        c["movie_id"] for c in client.get("/onboarding", headers=alice).json()["cards"]
    ]
    skip_id = send(client, alice, ids[0], "skip")
    assert client.get("/onboarding", headers=alice).json()["resolved"] == 1
    send(client, alice, ids[0], "undo", supersedes_event_id=skip_id)
    body = client.get("/onboarding", headers=alice).json()
    assert body["resolved"] == 0 and body["cards"][0]["movie_id"] == ids[0]


def test_onboarding_complete(
    client: TestClient, session: Session, clock: Clock, alice: Headers
) -> None:
    assert client.get(f"/users/{uid(alice)}").json()["onboarding_done"] is False
    r = client.post("/onboarding/complete", headers=alice)
    assert r.status_code == 200 and r.json() == {"onboarding_done": True}
    user = session.get(User, uid(alice))
    assert user is not None and user.onboarded_at == clock.now
    clock.advance(DAY)
    assert client.post("/onboarding/complete", headers=alice).json() == {
        "onboarding_done": True
    }
    session.expire_all()
    assert user.onboarded_at == T0  # idempotent: not overwritten
    assert client.get(f"/users/{uid(alice)}").json()["onboarding_done"] is True
    body = client.get("/onboarding", headers=alice).json()
    assert body["done"] is True and body["resolved"] == 0 and len(body["cards"]) == 30


# --- events: idempotency and validation -------------------------------------------------------


def test_duplicate_event_id_is_ignored(
    client: TestClient, session: Session, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    e = ev(movie, "like")
    body = post(client, alice, e, e)
    assert body == {
        "accepted": [e["event_id"]],
        "duplicates": [e["event_id"]],
        "rejected": [],
    }
    again = post(client, alice, e)
    assert again == {"accepted": [], "duplicates": [e["event_id"]], "rejected": []}
    assert len(list(session.scalars(select(Event)))) == 1


def test_duplicate_with_different_payload_changes_nothing(
    client: TestClient, session: Session, alice: Headers
) -> None:
    a, b = sorted(eligible_ids(client, alice))[:2]
    e = ev(a, "like")
    post(client, alice, e)
    clash = {**e, "movie_id": b, "action": "dislike"}
    assert post(client, alice, clash)["duplicates"] == [e["event_id"]]
    assert list_ids(client, alice, "liked") == [a]
    assert list_ids(client, alice, "disliked") == []
    assert state_row(session, uid(alice), b) is None


def test_event_id_is_global_across_users(
    client: TestClient, alice: Headers, bob: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    e = ev(movie, "like")
    post(client, alice, e)
    assert post(client, bob, e)["duplicates"] == [e["event_id"]]
    assert list_ids(client, bob, "liked") == []


def test_rejections_do_not_stop_the_batch(client: TestClient, alice: Headers) -> None:
    a, b, c = sorted(eligible_ids(client, alice))[:3]
    bad_action = ev(a, "explode")
    bad_movie = ev(999999, "like")
    good1, good2 = ev(b, "like"), ev(c, "dislike")
    body = post(client, alice, good1, bad_action, bad_movie, good2)
    assert body["accepted"] == [good1["event_id"], good2["event_id"]]
    assert body["rejected"] == [
        {"event_id": bad_action["event_id"], "reason": "unknown_action"},
        {"event_id": bad_movie["event_id"], "reason": "unknown_movie"},
    ]
    assert list_ids(client, alice, "liked") == [b]
    assert list_ids(client, alice, "disliked") == [c]


def test_rejected_events_are_not_stored(
    client: TestClient, session: Session, alice: Headers
) -> None:
    e = ev(999999, "like")
    post(client, alice, e)
    assert list(session.scalars(select(Event))) == []
    # The id was never consumed, so a corrected resend is accepted.
    movie = sorted(eligible_ids(client, alice))[0]
    assert post(client, alice, {**e, "movie_id": movie})["accepted"] == [e["event_id"]]


def test_impression_validation(
    client: TestClient, alice: Headers, bob: Headers
) -> None:
    cards = client.get("/deck?n=2", headers=alice).json()["cards"]
    mine, other = cards
    unknown = ev(mine["movie_id"], "like", impression_id="nope")
    wrong_movie = ev(mine["movie_id"], "like", impression_id=other["impression_id"])
    not_mine = ev(mine["movie_id"], "like", impression_id=mine["impression_id"])
    assert reasons(post(client, bob, unknown)) == ["bad_impression"]
    assert reasons(post(client, alice, unknown)) == ["bad_impression"]
    assert reasons(post(client, alice, wrong_movie)) == ["bad_impression"]
    assert reasons(post(client, bob, not_mine)) == ["bad_impression"]
    assert post(client, alice, not_mine)["accepted"] == [not_mine["event_id"]]


def test_client_ts_naive_is_utc_and_offsets_convert(
    client: TestClient, session: Session, alice: Headers
) -> None:
    a, b = sorted(eligible_ids(client, alice))[:2]
    naive = {**ev(a, "like"), "client_ts": "2026-05-01T10:00:00"}
    offset = {**ev(b, "like"), "client_ts": "2026-05-01T10:00:00+02:00"}
    assert len(post(client, alice, naive, offset)["accepted"]) == 2
    rows = {e.event_id: e for e in session.scalars(select(Event))}
    assert rows[naive["event_id"]].client_ts == datetime(2026, 5, 1, 10, tzinfo=UTC)
    assert rows[offset["event_id"]].client_ts == datetime(2026, 5, 1, 8, tzinfo=UTC)
    assert rows[naive["event_id"]].server_ts == T0


def test_malformed_event_payloads_are_422(client: TestClient, alice: Headers) -> None:
    for bad in (
        {
            "events": [
                {
                    "event_id": "x",
                    "movie_id": "abc",
                    "action": "like",
                    "client_ts": T0.isoformat(),
                }
            ]
        },
        {"events": [{"event_id": "x", "movie_id": 1, "action": "like"}]},
        {
            "events": [
                {
                    "event_id": "",
                    "movie_id": 1,
                    "action": "like",
                    "client_ts": T0.isoformat(),
                }
            ]
        },
        {},
    ):
        assert client.post("/events", json=bad, headers=alice).status_code == 422
    assert post(client, alice) == {"accepted": [], "duplicates": [], "rejected": []}


def test_undo_and_supersede_validation(
    client: TestClient, alice: Headers, bob: Headers
) -> None:
    a, b = sorted(eligible_ids(client, alice))[:2]
    mine = send(client, alice, a, "like")
    theirs = send(client, bob, a, "like")

    def one(e: dict[str, Any], h: Headers = alice) -> list[str]:
        return reasons(post(client, h, e))

    assert one(ev(a, "undo")) == ["undo_requires_supersedes"]
    assert one(ev(a, "undo", supersedes_event_id=theirs)) == ["supersedes_not_found"]
    assert one(ev(a, "undo", supersedes_event_id="missing")) == ["supersedes_not_found"]
    assert one(ev(b, "undo", supersedes_event_id=mine)) == ["supersedes_movie_mismatch"]
    assert one(ev(a, "dislike", supersedes_event_id=theirs)) == ["supersedes_not_found"]
    assert one(ev(b, "dislike", supersedes_event_id=mine)) == [
        "supersedes_movie_mismatch"
    ]
    undo_id = send(client, alice, a, "undo", supersedes_event_id=mine)
    assert one(ev(a, "undo", supersedes_event_id=undo_id)) == ["supersedes_is_undo"]
    assert one(ev(a, "like", supersedes_event_id=undo_id)) == ["supersedes_is_undo"]
    # Nothing leaked into the other user's state.
    assert list_ids(client, bob, "liked") == [a]
    assert list_ids(client, alice, "liked") == []


@pytest.mark.parametrize(
    "action",
    [
        "watched_like",
        "watched_dislike",
        "watched_meh",
        "watched_superstar",
        "watchlist_remove",
    ],
)
def test_watchlist_only_actions_need_the_watchlist(
    client: TestClient, alice: Headers, action: str
) -> None:
    a, b = sorted(eligible_ids(client, alice))[:2]
    assert reasons(post(client, alice, ev(a, action))) == ["not_on_watchlist"]
    send(client, alice, a, "like")
    assert reasons(post(client, alice, ev(a, action))) == ["not_on_watchlist"]
    send(client, alice, b, "watchlist")
    assert len(post(client, alice, ev(b, action))["accepted"]) == 1
    # Once resolved off the watchlist, the same action is rejected again.
    assert reasons(post(client, alice, ev(b, action))) == ["not_on_watchlist"]


def test_batch_order_matters_for_watchlist_resolution(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    w, d = ev(movie, "watchlist"), ev(movie, "watched_dislike")
    body = post(client, alice, w, d)
    assert body["accepted"] == [w["event_id"], d["event_id"]]
    assert list_ids(client, alice, "disliked") == [movie]
    assert list_ids(client, alice, "watchlist") == []


# --- undo and re-rating -----------------------------------------------------------------------


def test_undo_restores_previous_state_skip_like_undo(
    client: TestClient, session: Session, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "skip")
    like_id = send(client, alice, movie, "like")
    assert list_ids(client, alice, "liked") == [movie]
    send(client, alice, movie, "undo", supersedes_event_id=like_id)
    row = state_row(session, uid(alice), movie)
    assert row is not None
    assert (row.action, row.skip_count, row.preference, row.seen) == (
        "skip",
        1,
        "none",
        "unknown",
    )
    assert list_ids(client, alice, "liked") == []
    assert client.get(f"/users/{uid(alice)}").json()["counts"]["rated"] == 0


def test_undo_restores_watchlist_after_watched(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "watchlist")
    watched = send(client, alice, movie, "watched_like")
    assert list_ids(client, alice, "watchlist") == []
    assert list_ids(client, alice, "liked") == [movie]
    send(client, alice, movie, "undo", supersedes_event_id=watched)
    assert list_ids(client, alice, "watchlist") == [movie]
    assert list_ids(client, alice, "liked") == []


def test_undo_of_only_event_removes_state(
    client: TestClient, session: Session, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    like_id = send(client, alice, movie, "like")
    assert movie not in eligible_ids(client, alice)
    send(client, alice, movie, "undo", supersedes_event_id=like_id)
    assert state_row(session, uid(alice), movie) is None
    assert movie in eligible_ids(client, alice)


def test_undo_still_works_after_app_reload(
    client: TestClient, settings: Settings, clock: Clock, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "skip")
    like_id = send(client, alice, movie, "like")
    reloaded = TestClient(create_app(settings, clock))
    assert list_ids(reloaded, alice, "liked") == [movie]
    send(reloaded, alice, movie, "undo", supersedes_event_id=like_id)
    assert list_ids(reloaded, alice, "liked") == []
    assert list_ids(client, alice, "liked") == []


def test_rerate_via_supersedes_moves_between_lists(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    liked = send(client, alice, movie, "like")
    assert list_ids(client, alice, "liked") == [movie]
    disliked = send(client, alice, movie, "dislike", supersedes_event_id=liked)
    assert list_ids(client, alice, "liked") == []
    assert list_ids(client, alice, "disliked") == [movie]
    send(client, alice, movie, "watchlist", supersedes_event_id=disliked)
    assert list_ids(client, alice, "disliked") == []
    assert list_ids(client, alice, "watchlist") == [movie]
    item = client.get("/lists?kind=watchlist", headers=alice).json()["items"][0]
    assert item["state"]["action"] == "watchlist"
    assert item["state"]["on_watchlist"] is True and item["state"]["seen"] == "no"


# --- resolved films and skip resurfacing ------------------------------------------------------


def test_resolved_film_never_returns_to_deck(
    client: TestClient, clock: Clock, catalog: Catalog, alice: Headers
) -> None:
    ids = sorted(eligible_ids(client, alice))
    assert ids == list(catalog.ids)
    simple = ["like", "dislike", "watchlist", "not_for_me"]
    resolved: dict[str, int] = {}
    for action, movie in zip(simple, ids, strict=False):
        send(client, alice, movie, action)
        resolved[action] = movie
    # Films that go through the watchlist first.
    for action, movie in zip(
        ["watched_like", "watched_dislike", "watchlist_remove"], ids[4:], strict=False
    ):
        send(client, alice, movie, "watchlist")
        send(client, alice, movie, action)
        resolved[action] = movie
    assert len(resolved) == 7
    expected = set(ids) - set(resolved.values())
    for _ in range(3):
        assert eligible_ids(client, alice) == expected
    clock.advance(3000 * DAY)
    assert eligible_ids(client, alice) == expected
    # Even asking for the whole deck at once never contains a resolved film.
    cards = client.get("/deck?n=50", headers=alice).json()["cards"]
    assert not {c["movie_id"] for c in cards} & set(resolved.values())


def test_skip_resurfaces_after_30_days_at_most_twice(
    client: TestClient, clock: Clock, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "skip")  # skip 1 at T0
    assert movie not in eligible_ids(client, alice)
    clock.advance(29 * DAY)
    assert movie not in eligible_ids(client, alice)
    clock.advance(DAY)
    assert movie in eligible_ids(client, alice)  # day 30

    send(client, alice, movie, "skip")  # skip 2 at day 30
    clock.advance(29 * DAY)
    assert movie not in eligible_ids(client, alice)
    clock.advance(DAY)
    assert movie in eligible_ids(client, alice)  # day 60

    send(client, alice, movie, "skip")  # skip 3: gone for good
    for days in (1, 29, 30, 365, 5000):
        clock.advance(days * DAY)
        assert movie not in eligible_ids(client, alice)


def test_skip_deadline_follows_settings(
    tmp_path: Path, curated_dir: Path, clock: Clock
) -> None:
    custom = Settings(
        db_url=f"sqlite:///{tmp_path / 'custom.db'}",
        curated_dir=str(curated_dir),
        skip_resurface_days=2,
        skip_max_resurfaces=0,
        deck_policy="random-v0",
    )
    c = TestClient(create_app(custom, clock))
    h = new_user(c, "Cleo")
    movie = sorted(eligible_ids(c, h))[0]
    send(c, h, movie, "skip")
    clock.advance(5 * DAY)
    assert movie not in eligible_ids(c, h)  # max_resurfaces=0: first skip is final


# --- lists ------------------------------------------------------------------------------------


def test_lists_filter_search_and_order(
    client: TestClient, clock: Clock, catalog: Catalog, alice: Headers
) -> None:
    ids = sorted(eligible_ids(client, alice))[:4]
    for movie in ids:
        send(client, alice, movie, "like")
        clock.advance(timedelta(minutes=1))
    assert list_ids(client, alice, "liked") == ids[::-1]  # newest first
    title = catalog.movies[ids[1]].title
    assert list_ids(client, alice, "liked", q=title.upper()) == [ids[1]]
    assert list_ids(client, alice, "liked", q=f"  {title[:4].lower()} ")[0] in ids
    assert list_ids(client, alice, "liked", q="no such title zzz") == []
    item = client.get("/lists?kind=liked", headers=alice).json()["items"][0]
    assert item["movie_id"] == ids[3]
    assert item["title"] == catalog.movies[ids[3]].title
    assert set(item["state"]) == {
        "action",
        "event_id",
        "seen",
        "preference",
        "on_watchlist",
        "superstar",
        "updated_at",
    }
    assert item["state"]["updated_at"].startswith("2026-06-01T12:03:00")
    assert "impression_id" not in item


def test_lists_validation(client: TestClient, alice: Headers) -> None:
    assert client.get("/lists?kind=nope", headers=alice).status_code == 422
    assert client.get("/lists", headers=alice).status_code == 422


def test_lists_skip_films_not_in_catalog(
    client: TestClient, session: Session, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "like")
    # A state row for a film dropped from the catalog is ignored.
    session.add(
        UserItemState(
            user_id=uid(alice),
            movie_id=9100,
            seen="yes",
            preference="like",
            on_watchlist=False,
            skip_count=0,
            action="like",
            event_id="ghost",
            updated_at=T0 + DAY,
        )
    )
    session.commit()
    assert list_ids(client, alice, "liked") == [movie]


def test_user_isolation(client: TestClient, alice: Headers, bob: Headers) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "like")
    send(client, alice, sorted(eligible_ids(client, alice))[0], "watchlist")
    for kind in ("liked", "disliked", "watchlist"):
        assert list_ids(client, bob, kind) == []
    assert movie in eligible_ids(client, bob)
    assert movie not in eligible_ids(client, alice)
    assert client.get(f"/users/{uid(bob)}").json()["counts"] == {
        "liked": 0,
        "disliked": 0,
        "meh": 0,
        "superstar": 0,
        "watchlist": 0,
        "rated": 0,
    }
    assert client.get("/onboarding", headers=bob).json()["resolved"] == 0


# --- watchlist REST wrappers ------------------------------------------------------------------


def test_watched_via_events_and_via_rest(client: TestClient, alice: Headers) -> None:
    a, b, c = sorted(eligible_ids(client, alice))[:3]
    for movie in (a, b, c):
        send(client, alice, movie, "watchlist")
    send(client, alice, a, "watched_like")
    assert list_ids(client, alice, "liked") == [a]

    r = client.post(f"/watchlist/{b}/watched", json={"liked": True}, headers=alice)
    assert r.status_code == 200
    body = r.json()
    assert body["state"]["action"] == "watched_like"
    assert body["state"]["on_watchlist"] is False
    assert (body["state"]["seen"], body["state"]["preference"]) == ("yes", "like")
    assert body["state"]["event_id"] == body["event_id"]

    r = client.post(f"/watchlist/{c}/watched", json={"liked": False}, headers=alice)
    assert r.json()["state"]["action"] == "watched_dislike"
    assert set(list_ids(client, alice, "liked")) == {a, b}
    assert list_ids(client, alice, "disliked") == [c]
    assert list_ids(client, alice, "watchlist") == []


def test_watched_rest_event_id_is_idempotent_and_undoable(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "watchlist")
    eid = str(uuid.uuid4())
    first = client.post(
        f"/watchlist/{movie}/watched",
        json={"liked": True, "event_id": eid},
        headers=alice,
    )
    assert first.status_code == 200 and first.json()["event_id"] == eid
    again = client.post(
        f"/watchlist/{movie}/watched",
        json={"liked": True, "event_id": eid},
        headers=alice,
    )
    assert again.status_code == 200 and again.json() == first.json()
    send(client, alice, movie, "undo", supersedes_event_id=eid)
    assert list_ids(client, alice, "watchlist") == [movie]


def test_watchlist_remove_rest(client: TestClient, alice: Headers) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "watchlist")
    eid = str(uuid.uuid4())
    r = client.delete(f"/watchlist/{movie}?event_id={eid}", headers=alice)
    assert r.status_code == 200
    body = r.json()
    assert body["event_id"] == eid
    assert body["state"]["action"] == "watchlist_remove"
    assert body["state"]["on_watchlist"] is False
    assert list_ids(client, alice, "watchlist") == []
    assert movie not in eligible_ids(client, alice)  # removed films stay resolved
    undo = send(client, alice, movie, "undo", supersedes_event_id=eid)
    assert undo and list_ids(client, alice, "watchlist") == [movie]


def test_watchlist_rest_without_event_id_uses_server_uuid(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "watchlist")
    r = client.delete(f"/watchlist/{movie}", headers=alice)
    assert uuid.UUID(r.json()["event_id"]).version == 4


def test_watchlist_rest_error_paths(
    client: TestClient, alice: Headers, bob: Headers
) -> None:
    a, b = sorted(eligible_ids(client, alice))[:2]
    assert client.delete(f"/watchlist/{a}", headers=alice).status_code == 409
    r = client.post(f"/watchlist/{a}/watched", json={"liked": True}, headers=alice)
    assert r.status_code == 409
    send(client, alice, a, "like")
    assert client.delete(f"/watchlist/{a}", headers=alice).status_code == 409
    send(client, alice, b, "watchlist")
    # Another user's watchlist is not mine.
    assert client.delete(f"/watchlist/{b}", headers=bob).status_code == 409
    assert client.delete("/watchlist/999999", headers=alice).status_code == 404
    r = client.post("/watchlist/999999/watched", json={"liked": True}, headers=alice)
    assert r.status_code == 404
    assert (
        client.post(f"/watchlist/{b}/watched", json={}, headers=alice).status_code
        == 422
    )
    assert list_ids(client, alice, "watchlist") == [b]


# --- meh and superstar ------------------------------------------------------------------------


def test_meh_and_superstar_events_lists_and_counts(
    client: TestClient, session: Session, alice: Headers
) -> None:
    a, b, c, d = sorted(eligible_ids(client, alice))[:4]
    send(client, alice, a, "meh")
    send(client, alice, b, "superstar")
    send(client, alice, c, "like")
    send(client, alice, d, "dislike")
    assert list_ids(client, alice, "meh") == [a]
    assert list_ids(client, alice, "superstar") == [b]
    # A superstar is a like: it is in the liked list too, a meh is not.
    assert set(list_ids(client, alice, "liked")) == {b, c}
    assert list_ids(client, alice, "disliked") == [d]
    counts = client.get(f"/users/{uid(alice)}").json()["counts"]
    assert counts == {
        "liked": 2,
        "disliked": 1,
        "meh": 1,
        "superstar": 1,
        "watchlist": 0,
        "rated": 4,
    }
    items = client.get("/lists", params={"kind": "superstar"}, headers=alice).json()
    assert items["items"][0]["state"]["superstar"] is True
    assert items["items"][0]["state"]["preference"] == "like"
    meh_state = client.get("/lists", params={"kind": "meh"}, headers=alice).json()
    assert meh_state["items"][0]["state"]["superstar"] is False
    assert meh_state["items"][0]["state"]["preference"] == "meh"
    # Rated films never return to the deck.
    assert {a, b, c, d}.isdisjoint(eligible_ids(client, alice))
    row = state_row(session, uid(alice), b)
    assert row is not None and row.superstar is True


def test_rerate_like_removes_star_and_undo_restores_it(
    client: TestClient, session: Session, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    star = send(client, alice, movie, "superstar")
    rerate = send(client, alice, movie, "like", supersedes_event_id=star)
    assert list_ids(client, alice, "superstar") == []
    assert list_ids(client, alice, "liked") == [movie]
    row = state_row(session, uid(alice), movie)
    assert row is not None and row.superstar is False
    send(client, alice, movie, "undo", supersedes_event_id=rerate)
    assert list_ids(client, alice, "superstar") == [movie]
    row = state_row(session, uid(alice), movie)
    assert row is not None and row.superstar is True
    # Re-rate to meh through the detail sheet: leaves liked and superstar.
    send(client, alice, movie, "meh", supersedes_event_id=rerate)
    assert list_ids(client, alice, "meh") == [movie]
    assert list_ids(client, alice, "liked") == []
    assert list_ids(client, alice, "superstar") == []


def test_watched_rest_with_rating(client: TestClient, alice: Headers) -> None:
    a, b, c, d, e = sorted(eligible_ids(client, alice))[:5]
    for movie in (a, b, c, d, e):
        send(client, alice, movie, "watchlist")

    def watched(movie: int, body: dict[str, Any]) -> dict[str, Any]:
        r = client.post(f"/watchlist/{movie}/watched", json=body, headers=alice)
        assert r.status_code == 200, r.text
        result: dict[str, Any] = r.json()["state"]
        return result

    star = watched(a, {"rating": "superstar"})
    assert (star["action"], star["preference"], star["superstar"]) == (
        "watched_superstar",
        "like",
        True,
    )
    assert star["on_watchlist"] is False and star["seen"] == "yes"
    meh = watched(b, {"rating": "meh"})
    assert (meh["action"], meh["preference"], meh["superstar"]) == (
        "watched_meh",
        "meh",
        False,
    )
    assert watched(c, {"rating": "like"})["action"] == "watched_like"
    assert watched(d, {"rating": "dislike"})["action"] == "watched_dislike"
    legacy = watched(e, {"liked": False})  # old clients keep working
    assert legacy["action"] == "watched_dislike"
    assert list_ids(client, alice, "superstar") == [a]
    assert list_ids(client, alice, "meh") == [b]
    assert set(list_ids(client, alice, "liked")) == {a, c}
    assert set(list_ids(client, alice, "disliked")) == {d, e}
    assert list_ids(client, alice, "watchlist") == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"rating": None, "liked": None},
        {"rating": "meh", "liked": True},
        {"rating": "bogus"},
    ],
)
def test_watched_rest_needs_exactly_one_of_rating_or_liked(
    client: TestClient, alice: Headers, body: dict[str, Any]
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    send(client, alice, movie, "watchlist")
    r = client.post(f"/watchlist/{movie}/watched", json=body, headers=alice)
    assert r.status_code == 422
    assert list_ids(client, alice, "watchlist") == [movie]


def test_watched_rest_rating_off_watchlist_is_409(
    client: TestClient, alice: Headers
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    r = client.post(
        f"/watchlist/{movie}/watched", json={"rating": "meh"}, headers=alice
    )
    assert r.status_code == 409


def test_onboarding_meh_resolves_and_superstar_counts_as_liked_genre(
    client: TestClient, alice: Headers, catalog: Catalog
) -> None:
    body = client.get("/onboarding", headers=alice).json()
    first, second = body["cards"][0]["movie_id"], body["cards"][1]["movie_id"]
    send(client, alice, first, "meh")
    send(client, alice, second, "superstar")
    after = client.get("/onboarding", headers=alice).json()
    assert after["resolved"] == 2
    assert first not in {c["movie_id"] for c in after["cards"]}
    genres = {g["genre"]: g["count"] for g in after["liked_genres"]}
    assert genres == dict.fromkeys(catalog.movies[second].card()["genres"], 1)


def test_deck_adapter_reads_real_superstar_and_meh_rows(
    client: TestClient, session: Session, alice: Headers
) -> None:
    a, b, c = sorted(eligible_ids(client, alice))[:3]
    send(client, alice, a, "superstar")
    send(client, alice, b, "meh")
    send(client, alice, c, "like")
    session.expire_all()
    rows = {
        r.movie_id: r
        for r in session.scalars(
            select(UserItemState).where(UserItemState.user_id == uid(alice))
        )
    }
    state = deck.to_user_state(uid(alice), [a, b, c], rows, T0, set(), 30, 2, seed=1)
    assert dict(state.feedback) == {
        a: Action.SUPERSTAR,
        b: Action.SEEN_NEUTRAL,
        c: Action.LIKE,
    }


# --- rebuild equality -------------------------------------------------------------------------


def test_rebuild_matches_api_maintained_state(
    client: TestClient,
    settings: Settings,
    session: Session,
    clock: Clock,
    alice: Headers,
    bob: Headers,
) -> None:
    ids = sorted(eligible_ids(client, alice))
    onboarding_cards = client.get("/onboarding", headers=alice).json()["cards"]
    (m1, m2, m3, m4, m5, m6, m7, m8, m9, m10) = ids[:10]

    send(client, alice, m1, "like")
    clock.advance(timedelta(hours=1))
    send(client, alice, m2, "skip")
    skip_like = send(client, alice, m2, "like")
    send(client, alice, m2, "undo", supersedes_event_id=skip_like)
    liked = send(client, alice, m3, "like")
    send(client, alice, m3, "dislike", supersedes_event_id=liked)
    send(client, alice, m4, "watchlist")
    clock.advance(timedelta(hours=1))
    watched = send(client, alice, m4, "watched_like")
    send(client, alice, m4, "undo", supersedes_event_id=watched)
    send(client, alice, m5, "watchlist")
    send(client, alice, m5, "watchlist_remove")
    send(client, alice, m6, "not_for_me")
    send(client, alice, m7, "watchlist")
    send(client, alice, m7, "watched_dislike")
    only = send(client, alice, m8, "like")
    send(client, alice, m8, "undo", supersedes_event_id=only)
    send(client, alice, onboarding_cards[0]["movie_id"], "like")
    send(client, bob, m1, "dislike")
    send(client, bob, m9, "skip")
    send(client, bob, m10, "watchlist")
    # Deck and onboarding calls (at moving times) add impressions for skipped films too.
    clock.advance(31 * DAY)
    client.get("/deck?n=50", headers=bob)
    client.get("/deck?n=50", headers=alice)
    clock.advance(DAY)
    client.get("/onboarding", headers=bob)
    send(client, bob, m9, "skip")
    clock.advance(40 * DAY)
    client.get("/deck?n=50", headers=bob)

    before = snapshot(session)
    assert len(before) >= 9
    session.expunge_all()
    rebuild_user_item_state(session)
    session.commit()
    assert snapshot(session) == before
    # The API keeps working off the rebuilt table.
    assert set(list_ids(client, alice, "liked")) == {
        m1,
        onboarding_cards[0]["movie_id"],
    }


# --- static -----------------------------------------------------------------------------------


def test_static_absent_by_default_in_checkout_without_ui(
    settings: Settings, clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_module, "STATIC_DIR", tmp_path / "missing")
    c = TestClient(create_app(settings, clock))
    assert c.get("/").status_code == 404
    assert c.get("/static/app.js").status_code == 404
    assert c.get("/health").status_code == 200


def test_static_served_when_present(
    settings: Settings, clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>NextWatch</title>")
    (static / "app.js").write_text("console.log(1)")
    monkeypatch.setattr(main_module, "STATIC_DIR", static)
    c = TestClient(create_app(settings, clock))
    root = c.get("/")
    assert root.status_code == 200 and "NextWatch" in root.text
    assert c.get("/static/app.js").text == "console.log(1)"
    assert "access-control-allow-origin" not in root.headers


@pytest.mark.parametrize(
    "action",
    [
        "skip",
        "watched_like",
        "watched_dislike",
        "watched_meh",
        "watched_superstar",
        "watchlist_remove",
    ],
)
def test_supersedes_only_allowed_for_rerate_actions(
    client: TestClient, session: Session, alice: Headers, action: str
) -> None:
    movie = sorted(eligible_ids(client, alice))[0]
    liked = send(client, alice, movie, "like")
    before = snapshot(session)
    body = post(client, alice, ev(movie, action, supersedes_event_id=liked))
    assert reasons(body) == ["supersedes_not_allowed"]
    assert body["accepted"] == []
    assert snapshot(session) == before
    assert list_ids(client, alice, "liked") == [movie]
    # Same rule when the film is on the watchlist (so the action itself would be valid).
    other = sorted(eligible_ids(client, alice))[0]
    wl = send(client, alice, other, "watchlist")
    body = post(client, alice, ev(other, action, supersedes_event_id=wl))
    assert reasons(body) == ["supersedes_not_allowed"]
    assert list_ids(client, alice, "watchlist") == [other]
