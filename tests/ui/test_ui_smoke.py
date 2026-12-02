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
from playwright.sync_api import ConsoleMessage, Page, ViewportSize, expect

from apps.api.main import create_app
from apps.api.settings import Settings

pytestmark = pytest.mark.ui

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "m4_2" / "catalog.json"
SYSTEM_CHROMIUM = Path("/opt/pw-browsers/chromium")


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    args = dict(browser_type_launch_args)
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    path = explicit or (str(SYSTEM_CHROMIUM) if SYSTEM_CHROMIUM.exists() else None)
    if path:
        args["executable_path"] = path
        args["args"] = [*args.get("args", []), "--no-sandbox"]
    return args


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
                "vote_count": pd.array([m["vote_count"] for m in films], dtype="float64"),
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
    settings = Settings(db_url=f"sqlite:///{root / 'nextwatch.db'}", curated_dir=str(curated))
    app = create_app(settings)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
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
    user_id = int(page.evaluate("() => JSON.parse(localStorage.getItem('nextwatch.user')).user_id"))

    # swipe five cards: like, dislike, watchlist, not_for_me, skip
    seen: list[int] = []
    for n, key in enumerate(["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "s"], start=1):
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
