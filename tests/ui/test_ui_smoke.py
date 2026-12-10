"""Playwright smoke test for the swipe UI: onboarding, persistence and undo against a live app.

Run with ``pixi run test-ui``. Uses a synthetic catalog and a temporary database, no real data and
no network (requests to the TMDB image host are aborted so the generated poster art renders).
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import uvicorn
from playwright.sync_api import ConsoleMessage, FloatRect, Page, ViewportSize, expect

from apps.api.main import create_app
from apps.api.settings import Settings

pytestmark = pytest.mark.ui
SHOTS = os.environ.get(
    "NEXTWATCH_SHOTS"
)  # set to a directory to also save review screenshots

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "m4_2" / "catalog.json"
SYSTEM_CHROMIUM = Path("/opt/pw-browsers/chromium")


@pytest.fixture(scope="session")
def browser_type_launch_args(
    browser_type_launch_args: dict[str, Any],
) -> dict[str, Any]:
    args = dict(browser_type_launch_args)
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    path = explicit or (str(SYSTEM_CHROMIUM) if SYSTEM_CHROMIUM.exists() else None)
    if path:
        args["executable_path"] = path
        args["args"] = [*args.get("args", []), "--no-sandbox"]
    return args


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict[str, Any]) -> dict[str, Any]:
    return {**browser_context_args, "device_scale_factor": 2}


def _write_curated(out: Path) -> None:
    """Write the minimal curated parquet files from the synthetic catalog fixture."""
    spec: dict[str, Any] = json.loads(FIXTURE.read_text())
    films: list[dict[str, Any]] = spec["movies"]
    out.mkdir()
    tables = {
        "catalog": pd.DataFrame(
            {
                "movie_id": pd.array(
                    [m["movie_id"] for m in films if m["in_catalog"]], dtype="int64"
                ),
                "catalog_version": spec["catalog_version"],
                "decade": 1980,
                "lang_group": "other",
                "bucket_rank": 1,
            }
        ),
        "movies": pd.DataFrame(
            {
                "movie_id": pd.array([m["movie_id"] for m in films], dtype="int64"),
                "title": [m["title"] for m in films],
                "overview": [m["overview"] for m in films],
                "release_date": [m["release_date"] for m in films],
                "runtime": pd.array([m["runtime"] for m in films], dtype="float64"),
                "vote_count": pd.array(
                    [m["vote_count"] for m in films], dtype="float64"
                ),
                "poster_path": [m["poster_path"] for m in films],
            }
        ),
        "movie_genres": pd.DataFrame(
            [
                {"movie_id": m["movie_id"], "genre_id": 1000 + i, "genre_name": g}
                for m in films
                for i, g in enumerate(m["genres"])
            ],
            columns=["movie_id", "genre_id", "genre_name"],
        ),
        "movie_crew": pd.DataFrame(
            [
                {
                    "movie_id": m["movie_id"],
                    "person_id": 1,
                    "name": name,
                    "job": job,
                    "department": "Crew",
                }
                for m in films
                for job, name in m["crew_extra"]
            ]
            + [
                {
                    "movie_id": m["movie_id"],
                    "person_id": 2 + i,
                    "name": name,
                    "job": "Director",
                    "department": "Directing",
                }
                for m in films
                for i, name in enumerate(m["directors"])
            ],
            columns=["movie_id", "person_id", "name", "job", "department"],
        ),
        "movie_cast": pd.DataFrame(
            [
                {
                    "movie_id": m["movie_id"],
                    "person_id": 100 + i,
                    "name": name,
                    "cast_order": float(order),
                }
                for m in films
                for i, (name, order) in enumerate(m["cast"])
            ],
            columns=["movie_id", "person_id", "name", "cast_order"],
        ),
        "movie_collection": pd.DataFrame(
            [
                {"movie_id": m["movie_id"], "collection_id": m["collection_id"]}
                for m in films
                if m["collection_id"] is not None
            ],
            columns=["movie_id", "collection_id"],
        ),
    }
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    root = tmp_path_factory.mktemp("ui_smoke")
    curated = root / "curated"
    _write_curated(curated)
    settings = Settings(
        db_url=f"sqlite:///{root / 'nextwatch.db'}", curated_dir=str(curated)
    )
    app = create_app(settings)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()

    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 15
    while True:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=1):
                break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)
    try:
        yield base
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


def _api(base: str, path: str, user_id: int) -> Any:
    req = urllib.request.Request(f"{base}{path}", headers={"X-User-Id": str(user_id)})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def _top_id(page: Page) -> int:
    card = page.get_by_test_id("card")
    expect(card).to_have_count(1)
    return int(card.get_attribute("data-movie-id") or "-1")


def _wait_queue_empty(page: Page) -> None:
    page.wait_for_function(
        "() => JSON.parse(localStorage.getItem('nextwatch.queue') || '[]').length === 0"
    )


def _count_is(page: Page, n: int) -> None:
    expect(page.get_by_test_id("ob-count")).to_have_text(re.compile(rf"^{n}\b"))


@pytest.mark.parametrize(
    "viewport",
    [ViewportSize(width=390, height=844), ViewportSize(width=1280, height=800)],
    ids=["phone", "desktop"],
)
def test_onboarding_swipe_persist_undo(
    page: Page, live_server: str, viewport: ViewportSize
) -> None:
    errors: list[str] = []

    def on_console(msg: ConsoleMessage) -> None:
        # Failed image loads are expected: image.tmdb.org is blocked.
        if msg.type == "error" and "Failed to load resource" not in msg.text:
            errors.append(msg.text)

    page.on("console", on_console)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("**/image.tmdb.org/**", lambda route: route.abort())
    page.set_viewport_size(viewport)

    # landing -> sign in -> how it works -> onboarding
    page.goto(live_server)
    expect(page.get_by_test_id("screen-landing")).to_be_visible()
    page.get_by_test_id("go-signin").click()
    expect(page.get_by_test_id("screen-signin")).to_be_visible()
    page.get_by_test_id("name-input").fill(f"Tester{uuid.uuid4().hex[:8]}")
    page.get_by_test_id("signin-submit").click()
    expect(page.get_by_test_id("screen-how")).to_be_visible()
    page.get_by_test_id("start-onboarding").click()
    expect(page.get_by_test_id("screen-onboard")).to_be_visible()
    _count_is(page, 0)
    user_id = int(
        page.evaluate(
            "() => JSON.parse(localStorage.getItem('nextwatch.user')).user_id"
        )
    )

    # swipe five cards: like, dislike, watchlist, not_for_me, skip
    seen: list[int] = []
    for n, key in enumerate(
        ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "s"], start=1
    ):
        seen.append(_top_id(page))
        page.keyboard.press(key)
        _count_is(page, n)
    assert len(set(seen)) == 5
    expect(page.get_by_test_id("ob-count")).to_have_text("5 of 30")
    _wait_queue_empty(page)

    liked = _api(live_server, "/lists?kind=liked", user_id)["items"]
    disliked = _api(live_server, "/lists?kind=disliked", user_id)["items"]
    watchlist = _api(live_server, "/lists?kind=watchlist", user_id)["items"]
    assert [i["movie_id"] for i in liked] == [seen[0]]
    assert [i["movie_id"] for i in disliked] == [seen[1]]
    assert [i["movie_id"] for i in watchlist] == [seen[2]]
    assert _api(live_server, "/onboarding", user_id)["resolved"] == 5

    # reload resumes onboarding at 5 with a fresh top card
    page.reload()
    expect(page.get_by_test_id("screen-onboard")).to_be_visible()
    _count_is(page, 5)
    assert _top_id(page) not in seen

    # undo the skip: back to 4 with the skipped film on top
    page.keyboard.press("Backspace")
    _count_is(page, 4)
    assert _top_id(page) == seen[4]
    _wait_queue_empty(page)
    page.reload()
    expect(page.get_by_test_id("screen-onboard")).to_be_visible()
    _count_is(page, 4)
    assert _api(live_server, "/onboarding", user_id)["resolved"] == 4

    # the undo stack survives the reload: undo the not_for_me swipe
    page.keyboard.press("Backspace")
    _count_is(page, 3)
    assert _top_id(page) == seen[3]
    _wait_queue_empty(page)
    assert _api(live_server, "/onboarding", user_id)["resolved"] == 3

    assert errors == []


def _post(base: str, path: str, user_id: int) -> None:
    req = urllib.request.Request(
        f"{base}{path}", method="POST", headers={"X-User-Id": str(user_id)}
    )
    with urllib.request.urlopen(req, timeout=5):
        pass


def _shot(page: Page, name: str) -> None:
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.wait_for_timeout(500)  # let the sheet / card animations settle
        page.screenshot(path=str(Path(SHOTS) / name))


def _box(page: Page, test_id: str) -> FloatRect:
    box = page.get_by_test_id(test_id).bounding_box()
    assert box is not None, test_id
    return box


def _overlap(a: FloatRect, b: FloatRect) -> bool:
    return not (
        a["x"] + a["width"] <= b["x"]
        or b["x"] + b["width"] <= a["x"]
        or a["y"] + a["height"] <= b["y"]
        or b["y"] + b["height"] <= a["y"]
    )


def _states(base: str, kind: str, user_id: int) -> dict[int, dict[str, Any]]:
    items = _api(base, f"/lists?kind={kind}", user_id)["items"]
    return {i["movie_id"]: i["state"] for i in items}


def test_meh_and_superstar(page: Page, live_server: str) -> None:
    errors: list[str] = []
    page.on(
        "console",
        lambda m: (
            errors.append(m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None
        ),
    )
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("**/image.tmdb.org/**", lambda route: route.abort())
    page.set_viewport_size(ViewportSize(width=390, height=844))

    page.goto(live_server)
    page.get_by_test_id("go-signin").click()
    page.get_by_test_id("name-input").fill(f"Tester{uuid.uuid4().hex[:8]}")
    page.get_by_test_id("signin-submit").click()
    page.get_by_test_id("start-onboarding").click()
    expect(page.get_by_test_id("screen-onboard")).to_be_visible()
    _count_is(page, 0)
    uid = int(
        page.evaluate(
            "() => JSON.parse(localStorage.getItem('nextwatch.user')).user_id"
        )
    )

    # layout at 390x844: star in the card's top-right quadrant, Meh pill and Skip clear of everything
    _top_id(page)
    card, star = _box(page, "card"), _box(page, "act-superstar")
    meh, skip = _box(page, "act-meh"), _box(page, "act-skip")
    assert star["x"] >= card["x"] + card["width"] / 2
    assert star["y"] + star["height"] <= card["y"] + card["height"] / 2
    assert star["x"] + star["width"] <= card["x"] + card["width"]
    four = [
        _box(page, f"act-{a}") for a in ("dislike", "not_for_me", "watchlist", "like")
    ]
    deck = page.locator("#obDeck").bounding_box()
    assert deck is not None
    assert not _overlap(meh, skip)
    assert not any(_overlap(r, b) for r in (meh, skip) for b in four)
    assert abs((meh["x"] + meh["width"] / 2) - 195) <= 2  # pill centred
    assert 0 <= deck["x"] + deck["width"] - (skip["x"] + skip["width"]) <= 40
    for r in (meh, skip, *four):
        assert 0 <= r["x"] and r["x"] + r["width"] <= 390
        assert r["y"] + r["height"] <= 844
    assert page.evaluate("() => document.documentElement.scrollWidth") <= 390
    _shot(page, "02_onboarding.png")

    # the star is front-only: hidden on the flipped back
    page.keyboard.press("Space")
    expect(page.get_by_test_id("act-superstar")).to_be_hidden()
    page.keyboard.press("Space")
    expect(page.get_by_test_id("act-superstar")).to_be_visible()

    # star tap = like + superstar; undo restores the card
    a = _top_id(page)
    page.get_by_test_id("act-superstar").click()
    _count_is(page, 1)
    _wait_queue_empty(page)
    assert _states(live_server, "liked", uid)[a]["superstar"] is True
    assert _states(live_server, "liked", uid)[a]["preference"] == "like"
    page.get_by_test_id("undo").click()
    _count_is(page, 0)
    assert _top_id(page) == a
    _wait_queue_empty(page)
    assert _states(live_server, "superstar", uid) == {}
    page.get_by_test_id("act-superstar").click()
    _count_is(page, 1)

    # Meh pill, then keyboard M and F
    b = _top_id(page)
    page.get_by_test_id("act-meh").click()
    _count_is(page, 2)
    c = _top_id(page)
    page.keyboard.press("m")
    _count_is(page, 3)
    d = _top_id(page)
    page.keyboard.press("f")
    _count_is(page, 4)
    _wait_queue_empty(page)
    assert {b, c} == set(_states(live_server, "meh", uid))
    assert all(
        s["preference"] == "meh" for s in _states(live_server, "meh", uid).values()
    )
    assert {a, d} == set(_states(live_server, "superstar", uid))
    assert {a, d} == set(
        _states(live_server, "liked", uid)
    )  # superstars count as liked

    # finish onboarding and go to Tonight: plain like, a watchlist film, a superstar from the Tonight deck
    _post(live_server, "/onboarding/complete", uid)
    page.reload()
    expect(page.get_by_test_id("screen-home")).to_be_visible()
    e = _top_id(page)
    page.keyboard.press("ArrowRight")
    expect(page.get_by_test_id("card")).not_to_have_attribute("data-movie-id", str(e))
    w = _top_id(page)
    page.keyboard.press("ArrowUp")
    expect(page.get_by_test_id("card")).not_to_have_attribute("data-movie-id", str(w))
    _top_id(page)
    expect(page.locator("#toast")).not_to_have_class(re.compile(r"\bon\b"))
    _shot(page, "01_deck.png")
    f = _top_id(page)
    page.get_by_test_id("act-superstar").click()
    expect(page.get_by_test_id("card")).not_to_have_attribute("data-movie-id", str(f))
    _wait_queue_empty(page)
    assert _states(live_server, "superstar", uid).keys() == {a, d, f}

    # Watchlist tab: Meh list
    page.get_by_test_id("tab-watch").click()
    page.get_by_test_id("seg-meh").click()
    expect(page.get_by_test_id("list-item")).to_have_count(2)
    expect(
        page.locator(f'[data-testid="list-item"][data-movie-id="{b}"]')
    ).to_be_visible()
    _shot(page, "05_meh_list.png")

    # Liked list: the badge sits on the superstars only; "★ only" filters
    page.get_by_test_id("seg-liked").click()
    expect(page.get_by_test_id("list-item")).to_have_count(4)  # a, d, f stars + e
    expect(page.get_by_test_id("badge-superstar")).to_have_count(3)
    expect(
        page.locator(f'[data-movie-id="{e}"] [data-testid="badge-superstar"]')
    ).to_have_count(0)
    _shot(page, "04_liked_list.png")
    page.get_by_test_id("star-only").click()
    expect(page.get_by_test_id("list-item")).to_have_count(3)
    expect(
        page.locator(f'[data-testid="list-item"][data-movie-id="{e}"]')
    ).to_have_count(0)
    _shot(page, "07_star_only.png")
    page.get_by_test_id("star-only").click()
    expect(page.get_by_test_id("list-item")).to_have_count(4)

    # movie sheet on a rated film: Meh and Loved it options, superstar pressed
    page.locator(f'[data-testid="list-item"][data-movie-id="{a}"]').click()
    expect(page.get_by_test_id("sheet-superstar")).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(page.get_by_test_id("sheet-like")).to_have_attribute("aria-pressed", "false")
    expect(page.get_by_test_id("sheet-meh")).to_have_attribute("aria-pressed", "false")
    _shot(page, "03_sheet.png")
    page.get_by_test_id("sheet-meh").click()  # re-rate superstar -> meh
    expect(page.get_by_test_id("sheet-meh")).to_have_attribute("aria-pressed", "true")
    page.get_by_test_id("sheet-close").click()
    _wait_queue_empty(page)
    assert _states(live_server, "meh", uid).keys() == {a, b, c}
    assert a not in _states(live_server, "superstar", uid)

    # a watchlist film marked Meh via the sheet leaves the watchlist
    page.get_by_test_id("seg-watchlist").click()
    page.locator(f'[data-testid="list-item"][data-movie-id="{w}"]').click()
    expect(page.get_by_test_id("sheet-watched_superstar")).to_be_visible()
    _shot(page, "06_sheet_watched.png")
    page.get_by_test_id("sheet-watched_meh").click()
    expect(page.get_by_test_id("list-item")).to_have_count(0)
    _wait_queue_empty(page)
    assert _states(live_server, "watchlist", uid) == {}
    assert _states(live_server, "meh", uid)[w]["preference"] == "meh"

    # settings counts include meh and the star count
    page.get_by_test_id("tab-settings").click()
    expect(page.get_by_test_id("counts")).to_have_text(
        re.compile(r"liked \(2 ★\) · 4 meh")
    )
    assert errors == []
