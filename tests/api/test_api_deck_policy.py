"""deck-v1 wiring (M5.5): the adapter, startup loading and fallback, /deck end to end, latency.

All data is synthetic and written to tmp_path: a curated catalog, an `item_vectors.npz` +
`manifest.json` in the format `apps.features.io.load_item_vectors` reads, and a tiny params file.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from fastapi.testclient import TestClient
from sqlalchemy import select

import apps.api.main as main_module
from apps.api.db import make_engine, make_session_factory
from apps.api.deck import FeedbackState, to_user_state
from apps.api.main import create_app
from apps.api.models import Impression
from apps.api.settings import Settings, get_settings
from apps.recsys.policy import Action

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
DAY = timedelta(days=1)
SOURCES = {"history", "discovery", "explore"}
Headers = dict[str, str]


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


# --- synthetic data ---------------------------------------------------------------------------

N_GENRES = 8
WEIGHTS = {"text": 1.0, "genre": 0.6}
PARAMS = {
    "features": {"weights": WEIGHTS},
    "deck": {"seed": 5, "batch_size": 20, "mix": {"max_per_collection": 2}},
}


def write_curated(
    out: Path, n: int, n_collections: int, first_id: int = 1000
) -> dict[int, int]:
    """Write the curated tables of an n-film catalog; returns {movie_id: collection_id}
    for the films that belong to a collection (every third film)."""
    ids = first_id + np.arange(n, dtype=np.int64)
    idx = np.arange(n)
    out.mkdir(parents=True, exist_ok=True)
    g1 = idx % N_GENRES
    g2 = (idx * 3 + 1) % N_GENRES
    genre_rows = pd.concat(
        [
            pd.DataFrame({"movie_id": ids, "genre_id": 10 + g1}),
            pd.DataFrame({"movie_id": ids[g2 != g1], "genre_id": 10 + g2[g2 != g1]}),
        ],
        ignore_index=True,
    )
    genre_rows["genre_name"] = "G" + genre_rows["genre_id"].astype(str)
    in_collection = idx % 3 == 0
    coll_ids = 500 + (idx[in_collection] // 3) % n_collections
    tables = {
        "catalog": pd.DataFrame(
            {
                "movie_id": ids,
                "catalog_version": "vt",
                "decade": 2000,
                "lang_group": "other",
                "bucket_rank": 1,
            }
        ),
        "movies": pd.DataFrame(
            {
                "movie_id": ids,
                "title": [f"Film {i}" for i in ids],
                "overview": "A made-up story.",
                "release_date": (
                    pd.Timestamp("1970-01-01")
                    + pd.to_timedelta(idx * 17 % 20000, unit="D")
                ).strftime("%Y-%m-%d"),
                "runtime": 90.0,
                "vote_count": 100.0,
                "poster_path": "/p.jpg",
                "popularity": (idx * 7919 % 1000) / 10.0,
            }
        ),
        "movie_genres": genre_rows[["movie_id", "genre_id", "genre_name"]],
        "movie_crew": pd.DataFrame(
            {
                "movie_id": ids,
                "person_id": 10 + idx % 53,
                "name": "Dir",
                "job": "Director",
                "department": "Directing",
            }
        ),
        "movie_cast": pd.DataFrame(
            {
                "movie_id": ids,
                "person_id": 1000 + idx % 211,
                "name": "Actor",
                "cast_order": 0.0,
            }
        ),
        "movie_collection": pd.DataFrame(
            {"movie_id": ids[in_collection], "collection_id": coll_ids}
        ),
    }
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    return dict(zip(ids[in_collection].tolist(), coll_ids.tolist(), strict=True))


def write_vectors(
    out: Path,
    n: int,
    n_cols: int,
    nnz: int,
    first_id: int = 1000,
    seed: int = 0,
    n_freq: int = N_GENRES,
    freq_nnz: int = 1,
) -> Path:
    """Write item_vectors.npz + manifest.json, shaped like the real item matrix.

    "text" is the long sparse tail: about nnz entries per row over n_cols columns drawn
    from a Zipf-like distribution (column of rank r has weight 1 / (r + 1)). "genre" is
    the small set of frequent columns: n_freq columns with about freq_nnz entries per row.
    Returns the npz path.
    """
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, n_cols + 1)
    tail_cols = rng.choice(n_cols, size=n * nnz, p=weights / weights.sum())
    text = sp.coo_matrix(
        (
            rng.random(n * nnz).astype(np.float32) + 0.1,
            (np.repeat(np.arange(n), nnz), tail_cols),
        ),
        shape=(n, n_cols),
    ).tocsr()
    genre = sp.coo_matrix(
        (
            np.ones(n * freq_nnz, dtype=np.float32),
            (
                np.repeat(np.arange(n), freq_nnz),
                rng.integers(0, n_freq, n * freq_nnz),
            ),
        ),
        shape=(n, n_freq),
    ).tocsr()
    X = sp.csr_matrix(sp.hstack([text, genre], format="csr", dtype=np.float32))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "item_vectors.npz",
        data=X.data,
        indices=X.indices,
        indptr=X.indptr,
        shape=np.asarray(X.shape, dtype=np.int64),
        movie_ids=first_id + np.arange(n, dtype=np.int64),
        missing_text=np.zeros(n, dtype=bool),
        missing_genre=np.zeros(n, dtype=bool),
    )
    manifest = {
        "feature_version": "t",
        "catalog_version": "vt",
        "n_items": n,
        "blocks": [
            {"name": "text", "offset": 0, "dim": n_cols, "n_missing": 0},
            {"name": "genre", "offset": n_cols, "dim": n_freq, "n_missing": 0},
        ],
        "weights": WEIGHTS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    return out / "item_vectors.npz"


@dataclass(frozen=True)
class World:
    root: Path
    curated: Path
    features: Path
    params: Path
    collection: dict[int, int]
    n: int

    def settings(self, db: Path, **overrides: Any) -> Settings:
        base: dict[str, Any] = {
            "db_url": f"sqlite:///{db}",
            "curated_dir": str(self.curated),
            "features_path": str(self.features / "item_vectors.npz"),
            "params_path": str(self.params),
        }
        return Settings(**{**base, **overrides})


def make_world(
    root: Path, n: int, n_collections: int, n_cols: int, nnz: int, **freq: int
) -> World:
    collection = write_curated(root / "curated", n, n_collections)
    write_vectors(root / "features", n, n_cols, nnz, **freq)
    params = root / "params.yaml"
    params.write_text(yaml.safe_dump(PARAMS))
    return World(root, root / "curated", root / "features", params, collection, n)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return make_world(tmp_path_factory.mktemp("deck_small"), 400, 16, n_cols=60, nnz=8)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def settings(world: World, tmp_path: Path) -> Settings:
    return world.settings(tmp_path / "nw.db")


@pytest.fixture
def client(settings: Settings, clock: Clock) -> TestClient:
    return TestClient(create_app(settings, clock))


def new_user(client: TestClient, name: str = "Alice") -> Headers:
    r = client.post("/users", json={"display_name": name})
    assert r.status_code == 200, r.text
    return {"X-User-Id": str(r.json()["user_id"])}


def swipe(
    client: TestClient, h: Headers, movie_id: int, action: str, impression_id: str
) -> None:
    event = {
        "event_id": str(uuid.uuid4()),
        "movie_id": movie_id,
        "action": action,
        "client_ts": T0.isoformat(),
        "impression_id": impression_id,
    }
    r = client.post("/events", json={"events": [event]}, headers=h)
    assert r.status_code == 200 and r.json()["accepted"] == [event["event_id"]], r.text


def impressions(settings: Settings) -> list[Impression]:
    with make_session_factory(make_engine(settings.db_url))() as session:
        return list(session.scalars(select(Impression)))


# --- adapter ----------------------------------------------------------------------------------


@dataclass
class Row:
    action: str
    preference: str = "none"
    on_watchlist: bool = False
    superstar: bool = False
    skip_count: int = 0
    last_skip_at: datetime | None = None
    updated_at: datetime = T0


IDS = list(range(1, 21))


def adapt(
    states: dict[int, Row], exclude: set[int] | None = None, now: datetime = T0
) -> Any:
    typed: dict[int, FeedbackState] = dict(states)
    return to_user_state(1, IDS, typed, now, exclude or set(), 30, 2, seed=9)


def test_mapping_of_current_state_to_actions() -> None:
    state = adapt(
        {
            1: Row("like", preference="like"),
            2: Row("dislike", preference="dislike"),
            3: Row("not_for_me", preference="not_for_me"),
            4: Row("watchlist", on_watchlist=True),
            # a plain skip inside the resurface delay
            5: Row("skip", skip_count=1, last_skip_at=T0 - 3 * DAY),
            # watchlist_remove that left no signal
            6: Row("watchlist_remove"),
            # watched_like / watched_dislike arrive as a preference
            7: Row("watched_like", preference="like"),
            8: Row("watched_dislike", preference="dislike"),
            # watchlisted first, then removed after a rating elsewhere: preference wins
            9: Row("like", preference="like", on_watchlist=False),
            # a star is a like with the superstar flag; Meh is seen-but-neutral
            10: Row("superstar", preference="like", superstar=True),
            11: Row("meh", preference="meh"),
        }
    )
    assert dict(state.feedback) == {
        1: Action.LIKE,
        2: Action.DISLIKE,
        3: Action.NOT_FOR_ME,
        4: Action.WATCHLIST,
        5: Action.SKIP,
        6: Action.SKIP,
        7: Action.LIKE,
        8: Action.DISLIKE,
        9: Action.LIKE,
        10: Action.SUPERSTAR,
        11: Action.SEEN_NEUTRAL,
    }
    assert len(state.feedback) == 11  # one entry per row
    assert state.seed == 9 and state.user_id == 1


def test_rerating_uses_the_current_state_not_the_last_event() -> None:
    # like then re-rated to dislike: a single DISLIKE entry. A later watchlist_remove
    # after a watchlist leaves "none", which is a SKIP-like entry, never a stale WATCHLIST.
    state = adapt(
        {
            1: Row("dislike", preference="dislike", updated_at=T0 + DAY),
            2: Row("watchlist_remove", on_watchlist=False, updated_at=T0),
        }
    )
    assert state.feedback == [(2, Action.SKIP), (1, Action.DISLIKE)]


def test_feedback_is_ordered_by_updated_at_then_movie_id() -> None:
    state = adapt(
        {
            5: Row("like", preference="like", updated_at=T0 + 2 * DAY),
            3: Row("like", preference="like", updated_at=T0),
            9: Row("dislike", preference="dislike", updated_at=T0),
            1: Row("watchlist", on_watchlist=True, updated_at=T0 + DAY),
        }
    )
    assert [m for m, _ in state.feedback] == [3, 9, 1, 5]


def test_resolved_films_are_not_eligible_and_stay_in_feedback() -> None:
    states = {
        1: Row("like", preference="like"),
        2: Row("watchlist", on_watchlist=True),
        3: Row("not_for_me", preference="not_for_me"),
        4: Row("watchlist_remove"),
    }
    state = adapt(states)
    assert state.eligible.tolist() == [m for m in IDS if m not in states]
    assert {m for m, _ in state.feedback} == set(states)
    assert state.candidates().tolist() == state.eligible.tolist()


def test_skip_that_may_resurface_is_eligible_and_not_in_feedback() -> None:
    states = {
        1: Row("skip", skip_count=1, last_skip_at=T0 - 29 * DAY),  # too early
        2: Row("skip", skip_count=1, last_skip_at=T0 - 30 * DAY),  # resurfaces now
        3: Row("skip", skip_count=3, last_skip_at=T0 - 90 * DAY),  # too many skips
    }
    state = adapt(states)
    assert 2 in state.eligible and 1 not in state.eligible and 3 not in state.eligible
    assert dict(state.feedback) == {1: Action.SKIP, 3: Action.SKIP}
    assert 2 in state.candidates()
    # Once it has been skipped again inside the delay it is back in feedback.
    later = adapt({2: Row("skip", skip_count=2, last_skip_at=T0 - DAY)}, now=T0 + DAY)
    assert dict(later.feedback) == {2: Action.SKIP} and 2 not in later.eligible


def test_exclude_removes_films_from_eligible_only() -> None:
    state = adapt({1: Row("like", preference="like")}, exclude={2, 3})
    assert state.eligible.tolist() == [m for m in IDS if m not in (1, 2, 3)]
    assert state.feedback == [(1, Action.LIKE)]


def test_eligible_is_sorted_unique_int64_and_unknown_rows_are_dropped() -> None:
    typed: dict[int, FeedbackState] = {
        999: Row("like", preference="like"),  # not in the catalog
        3: Row("like", preference="like"),
    }
    state = to_user_state(1, [5, 3, 3, 1, 2], typed, T0, set(), 30, 2, seed=0)
    assert state.eligible.dtype == np.int64
    assert state.eligible.tolist() == [1, 2, 5]
    assert state.feedback == [(3, Action.LIKE)]


# --- settings ---------------------------------------------------------------------------------


def test_settings_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "NEXTWATCH_DECK_POLICY",
        "NEXTWATCH_FEATURES_PATH",
        "NEXTWATCH_PARAMS_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    s = get_settings()
    assert s.deck_policy == "deck-v1"
    assert s.features_path == "data/features/item_vectors.npz"
    assert s.params_path == "params.yaml"
    monkeypatch.setenv("NEXTWATCH_DECK_POLICY", "random-v0")
    monkeypatch.setenv("NEXTWATCH_FEATURES_PATH", "/x/v.npz")
    monkeypatch.setenv("NEXTWATCH_PARAMS_PATH", "/x/p.yaml")
    s = get_settings()
    assert (s.deck_policy, s.features_path, s.params_path) == (
        "random-v0",
        "/x/v.npz",
        "/x/p.yaml",
    )


def test_invalid_deck_policy_is_a_startup_error(world: World, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NEXTWATCH_DECK_POLICY"):
        create_app(world.settings(tmp_path / "nw.db", deck_policy="deck-v2"))


# --- fallback ---------------------------------------------------------------------------------


def random_only(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    """The app starts, warned, reports random-v0 and /deck serves random cards."""
    with caplog.at_level(logging.WARNING, logger="apps.api.deck"):
        client = TestClient(create_app(settings, Clock()))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "NEXTWATCH_DECK_POLICY=random-v0" in warnings[0].getMessage()
    assert client.get("/health").json()["deck_policy"] == "random-v0"
    h = new_user(client)
    r = client.get("/deck", params={"n": 10}, headers=h)
    assert r.status_code == 200 and len(r.json()["cards"]) == 10
    rows = impressions(settings)
    assert len(rows) == 10
    assert {(i.source, i.policy_version) for i in rows} == {("random", "random-v0")}


def test_missing_vectors_file_falls_back(
    world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "nowhere" / "item_vectors.npz"
    random_only(world.settings(tmp_path / "nw.db", features_path=str(missing)), caplog)
    assert str(missing) in caplog.text


def test_missing_manifest_falls_back(
    world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_vectors(tmp_path / "f", world.n, 60, 8)
    (tmp_path / "f" / "manifest.json").unlink()
    random_only(
        world.settings(
            tmp_path / "nw.db", features_path=str(tmp_path / "f" / "item_vectors.npz")
        ),
        caplog,
    )
    assert "manifest.json" in caplog.text


def test_missing_params_falls_back(
    world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    random_only(
        world.settings(tmp_path / "nw.db", params_path=str(tmp_path / "nope.yaml")),
        caplog,
    )
    assert "nope.yaml" in caplog.text


def test_mismatched_movie_ids_fall_back(
    world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    other = write_vectors(tmp_path / "f", world.n, 60, 8, first_id=5000)
    random_only(world.settings(tmp_path / "nw.db", features_path=str(other)), caplog)
    assert "do not match" in caplog.text


def test_random_policy_setting_ignores_existing_vectors(
    world: World,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("vectors must not be loaded for random-v0")

    monkeypatch.setattr(main_module.deck, "load_deck_engine", boom)
    settings = world.settings(tmp_path / "nw.db", deck_policy="random-v0")
    with caplog.at_level(logging.WARNING):
        client = TestClient(create_app(settings, Clock()))
    assert not caplog.records
    assert client.get("/health").json()["deck_policy"] == "random-v0"
    h = new_user(client)
    assert len(client.get("/deck", headers=h).json()["cards"]) == 20
    assert {(i.source, i.policy_version) for i in impressions(settings)} == {
        ("random", "random-v0")
    }


# --- deck-v1 over HTTP ------------------------------------------------------------------------


def test_health_reports_deck_v1(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["deck_policy"] == "deck-v1"
    assert body["catalog_size"] == 400


def test_deck_is_deterministic_for_the_same_state(client: TestClient) -> None:
    h = new_user(client)
    first = client.get("/deck", params={"n": 20}, headers=h).json()["cards"]
    for card, action in zip(
        first[:6], ["like", "dislike", "watchlist"] * 2, strict=True
    ):
        swipe(client, h, card["movie_id"], action, card["impression_id"])
    a = client.get("/deck", params={"n": 20}, headers=h).json()["cards"]
    b = client.get("/deck", params={"n": 20}, headers=h).json()["cards"]
    assert [c["movie_id"] for c in a] == [c["movie_id"] for c in b]
    assert len(a) == 20
    assert not {c["movie_id"] for c in a} & {c["movie_id"] for c in first[:6]}


def test_exclude_is_honoured_by_deck_v1(client: TestClient) -> None:
    h = new_user(client)
    first = [c["movie_id"] for c in client.get("/deck", headers=h).json()["cards"]]
    r = client.get("/deck", params={"exclude": ",".join(map(str, first))}, headers=h)
    again = [c["movie_id"] for c in r.json()["cards"]]
    assert len(again) == 20 and not set(first) & set(again)
    assert client.get("/deck", params={"exclude": "x"}, headers=h).status_code == 422


def drain(client: TestClient, h: Headers) -> set[int]:
    """Every film /deck can currently serve, page by page with `exclude`."""
    seen: set[int] = set()
    while True:
        r = client.get(
            "/deck", params={"n": 50, "exclude": ",".join(map(str, seen))}, headers=h
        )
        page = {c["movie_id"] for c in r.json()["cards"]}
        if not page:
            return seen
        seen |= page


def test_skipped_film_resurfaces_after_the_delay(
    client: TestClient, clock: Clock
) -> None:
    h = new_user(client)
    card = client.get("/deck", headers=h).json()["cards"][0]
    swipe(client, h, card["movie_id"], "skip", card["impression_id"])
    assert card["movie_id"] not in drain(client, h)
    clock.advance(29 * DAY)
    assert card["movie_id"] not in drain(client, h)
    clock.advance(2 * DAY)
    assert card["movie_id"] in drain(client, h)


def test_200_swipes_end_to_end(
    world: World, settings: Settings, client: TestClient, clock: Clock
) -> None:
    h = new_user(client)
    # Deterministic mix: like/dislike/watchlist/not_for_me/skip with skips and likes most common.
    pattern = [
        "like", "skip", "like", "dislike", "watchlist",
        "skip", "like", "not_for_me", "dislike", "skip",
    ]  # fmt: skip
    resolved: set[int] = set()
    served: list[int] = []
    swipes = 0
    while swipes < 200:
        r = client.get("/deck", params={"n": 10}, headers=h)
        assert r.status_code == 200, r.text
        cards = r.json()["cards"]
        assert cards
        ids = [c["movie_id"] for c in cards]
        assert len(set(ids)) == len(ids), "duplicates inside a batch"
        assert not set(ids) & resolved, "a resolved film was served again"
        per_collection = Counter(
            world.collection[m] for m in ids if m in world.collection
        )
        assert max(per_collection.values(), default=0) <= 2
        for card in cards:
            if swipes >= 200:
                break
            action = pattern[swipes % len(pattern)]
            swipe(client, h, card["movie_id"], action, card["impression_id"])
            if action != "skip":
                resolved.add(card["movie_id"])
            swipes += 1
            clock.advance(timedelta(seconds=1))
        served.extend(ids)
    # Skips cannot resurface inside 30 days, so no film is ever served twice.
    assert len(served) == len(set(served))
    rows = impressions(settings)
    assert len(rows) == len(served)
    assert {i.source for i in rows} <= SOURCES
    assert {"history", "discovery"} <= {i.source for i in rows}
    assert all(i.score is not None for i in rows)
    assert {i.policy_version for i in rows} == {"deck-v1"}


# --- latency ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def big_world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """20,000 films; ~59 nnz per row like the real matrix: ~10 over 80 frequent columns plus
    ~50 over a Zipf-like tail of 40k columns."""
    return make_world(
        tmp_path_factory.mktemp("deck_big"),
        20_000,
        40,
        n_cols=40_000,
        nnz=50,
        n_freq=80,
        freq_nnz=10,
    )


def thousand_events() -> list[dict[str, Any]]:
    """1,000 events over popular-ish films: 400 like, 250 dislike, 100 not_for_me,
    150 watchlist, 100 skip, in a fixed shuffled order."""
    idx = np.arange(20_000)
    popular = idx[(idx * 7919 % 1000) >= 500]  # popularity >= 50 in write_curated
    rng = np.random.default_rng(1)
    movies = 1000 + rng.permutation(popular)[:1000]
    actions = (
        ["like"] * 400
        + ["dislike"] * 250
        + ["not_for_me"] * 100
        + ["watchlist"] * 150
        + ["skip"] * 100
    )
    order = rng.permutation(1000)
    return [
        {
            "event_id": str(uuid.uuid4()),
            "movie_id": int(movies[i]),
            "action": actions[i],
            "client_ts": T0.isoformat(),
        }
        for i in order
    ]


def test_deck_latency_20k_films_1k_events(big_world: World, tmp_path: Path) -> None:
    """`/deck?n=20` over 20 calls for a user with 1,000 events on a 20,000-film catalog.

    Always asserts a loose regression bound (p95 < 1000 ms). The real budget (p95 < 200 ms)
    is asserted only when NEXTWATCH_PERF_TEST=1, because shared or cloud machines vary too
    much for a wall-clock budget in the default suite. To check it, run
    `NEXTWATCH_PERF_TEST=1 pixi run test` on a quiet machine.
    """
    settings = big_world.settings(tmp_path / "nw.db")
    clock = Clock()
    client = TestClient(create_app(settings, clock))
    assert client.get("/health").json()["deck_policy"] == "deck-v1"
    h = new_user(client)
    events = thousand_events()
    for start in range(0, 1000, 500):
        r = client.post(
            "/events", json={"events": events[start : start + 500]}, headers=h
        )
        assert r.status_code == 200 and not r.json()["rejected"], r.text
        clock.advance(timedelta(seconds=1))

    times: list[float] = []
    for _ in range(20):
        t = time.perf_counter()
        r = client.get("/deck", params={"n": 20}, headers=h)
        times.append((time.perf_counter() - t) * 1000)
        assert r.status_code == 200 and len(r.json()["cards"]) == 20
    p50, p95 = (float(np.percentile(times, q)) for q in (50, 95))
    print(f"/deck?n=20 over 20 calls: p50 {p50:.0f} ms, p95 {p95:.0f} ms")
    assert p95 < 1000, f"p95 {p95:.0f} ms exceeds the 1000 ms regression bound"
    if os.environ.get("NEXTWATCH_PERF_TEST") == "1":
        assert p95 < 200, f"p95 {p95:.0f} ms exceeds the 200 ms budget"
