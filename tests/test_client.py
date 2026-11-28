from __future__ import annotations

import threading
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from apps.ingest import client as client_module
from apps.ingest.client import TMDBClient, TMDBError

TOKEN = "secret-read-token-123"


def make_response(
    status: int = 200,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.headers = headers or {}
    response.json.return_value = json_body if json_body is not None else {}
    return response


def make_client(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[Any],
    **kwargs: Any,
) -> tuple[TMDBClient, MagicMock, list[float]]:
    sleeps: list[float] = []
    monkeypatch.setattr(client_module.time, "sleep", sleeps.append)
    session = MagicMock()
    session.get.side_effect = responses
    # Effectively no throttling by default, so `sleeps` only holds retry delays.
    kwargs.setdefault("rate_per_sec", 1e9)
    client = TMDBClient(session=session, **kwargs)
    return client, session, sleeps


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep tests independent of any local .env file.
    monkeypatch.setattr(client_module, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("TMDB_READ_RATE_PER_SEC", raising=False)


def test_bearer_header_sent_and_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TMDB_READ_ACCESS_TOKEN", TOKEN)
    client, session, _ = make_client(monkeypatch, [make_response(json_body={"ok": 1})])

    assert client.get("/movie/1", params={"language": "en-US"}) == {"ok": 1}

    (url,), kwargs = session.get.call_args
    assert kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert "api_key" not in kwargs["params"]
    assert "api_key" not in url
    assert TOKEN not in url
    assert kwargs["params"] == {"language": "en-US"}


def test_no_token_means_no_auth_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMDB_READ_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("TMDB_API_KEY", "legacy-key")
    client, session, _ = make_client(monkeypatch, [make_response(json_body={"ok": 1})])

    assert client.get("/movie/1") == {"ok": 1}

    _, kwargs = session.get.call_args
    assert "Authorization" not in kwargs["headers"]
    assert "api_key" not in kwargs["params"]
    assert "legacy-key" not in str(kwargs)


def test_429_retry_after_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session, sleeps = make_client(
        monkeypatch,
        [
            make_response(429, headers={"Retry-After": "2"}),
            make_response(200, json_body={"ok": 1}),
        ],
    )

    assert client.get("/movie/1") == {"ok": 1}

    assert session.get.call_count == 2
    assert sum(sleeps) >= 2
    assert 2.0 in sleeps


def test_429_without_usable_retry_after_falls_back_to_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, session, sleeps = make_client(
        monkeypatch,
        [
            make_response(
                429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}
            ),
            make_response(429),
            make_response(200, json_body={"ok": 1}),
        ],
    )

    assert client.get("/movie/1") == {"ok": 1}
    assert session.get.call_count == 3
    assert sleeps[:2] == [1.0, 2.0]


def test_5xx_is_retried_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session, sleeps = make_client(
        monkeypatch,
        [
            make_response(503),
            make_response(503),
            make_response(200, json_body={"ok": 1}),
        ],
    )

    assert client.get("/movie/1") == {"ok": 1}
    assert session.get.call_count == 3
    assert sleeps[:2] == [1.0, 2.0]


def test_5xx_exhausting_retries_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session, _ = make_client(
        monkeypatch, [make_response(500) for _ in range(10)], max_retries=3
    )

    with pytest.raises(TMDBError) as excinfo:
        client.get("/movie/1")

    assert excinfo.value.status_code == 500
    assert session.get.call_count == 4  # first attempt + 3 retries


def test_connection_error_retried_then_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    boom = requests.ConnectionError(f"/3/movie/1?api_key=abc Bearer {TOKEN}")
    client, session, _ = make_client(monkeypatch, [boom, boom, boom], max_retries=2)

    with pytest.raises(TMDBError) as excinfo:
        client.get("/movie/1")

    assert excinfo.value.status_code is None
    assert session.get.call_count == 3
    assert TOKEN not in str(excinfo.value)
    assert "api_key" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__


def test_timeout_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session, _ = make_client(
        monkeypatch,
        [requests.Timeout("slow"), make_response(200, json_body={"ok": 1})],
    )

    assert client.get("/movie/1") == {"ok": 1}
    assert session.get.call_count == 2


@pytest.mark.parametrize("status", [400, 401, 404])
def test_other_4xx_fails_fast(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    client, session, sleeps = make_client(monkeypatch, [make_response(status)])

    with pytest.raises(TMDBError) as excinfo:
        client.get("/movie/999")

    assert excinfo.value.status_code == status
    assert excinfo.value.path == "/movie/999"
    assert session.get.call_count == 1
    assert sleeps == []


def test_error_message_has_no_token_or_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TMDB_READ_ACCESS_TOKEN", TOKEN)
    client, _, _ = make_client(monkeypatch, [make_response(401)])

    with pytest.raises(TMDBError) as excinfo:
        client.get("/movie/1", params={"language": "en-US"})

    text = f"{excinfo.value!s} {excinfo.value!r}"
    assert TOKEN not in text
    assert "api_key" not in text
    assert "?" not in text
    assert "/movie/1" in text
    assert "401" in text


def test_rate_default_is_10(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMDB_READ_RATE_PER_SEC", raising=False)
    assert TMDBClient(session=MagicMock()).rate_per_sec == 10


def test_rate_env_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TMDB_READ_RATE_PER_SEC", "4")
    assert TMDBClient(session=MagicMock()).rate_per_sec == 4
    assert TMDBClient(rate_per_sec=2, session=MagicMock()).rate_per_sec == 2


def test_rate_limit_enforces_min_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(client_module.time, "monotonic", lambda: clock[0])
    client, _, sleeps = make_client(
        monkeypatch,
        [make_response(200, json_body={}), make_response(200, json_body={})],
        rate_per_sec=10,
    )

    client.get("/a")  # first request: no wait
    assert sleeps == []
    clock[0] += 0.04  # only 40 ms elapsed since the last request start
    client.get("/b")
    assert sleeps == [pytest.approx(0.06)]


def test_movie_details_requests_credits_keywords_release_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, session, _ = make_client(monkeypatch, [make_response(json_body={"id": 5})])

    assert client.movie_details(5, language="de-DE") == {"id": 5}

    (url,), kwargs = session.get.call_args
    assert url.endswith("/movie/5")
    assert kwargs["params"] == {
        "language": "de-DE",
        "append_to_response": "credits,keywords,release_dates",
    }


def test_throttle_spaces_request_starts_across_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Frozen clock: every caller sees the same "now", so the wait each one is
    # given is exactly its reserved slot offset. Slots must be distinct
    # multiples of min_interval whatever the thread interleaving.
    sleeps: list[float] = []
    sleeps_lock = threading.Lock()

    def record_sleep(seconds: float) -> None:
        with sleeps_lock:
            sleeps.append(seconds)

    monkeypatch.setattr(client_module.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(client_module.time, "sleep", record_sleep)
    client = TMDBClient(rate_per_sec=10, session=MagicMock())

    threads_n, calls_each = 8, 25

    def worker() -> None:
        for _ in range(calls_each):
            client._throttle()

    threads = [threading.Thread(target=worker) for _ in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total = threads_n * calls_each
    expected = [i * client.min_interval for i in range(1, total)]  # slot 0: no wait
    assert sorted(sleeps) == pytest.approx(expected)


def test_session_is_per_thread_unless_injected() -> None:
    injected = MagicMock()
    assert TMDBClient(session=injected).session is injected

    client = TMDBClient()
    main_session = client.session
    assert client.session is main_session
    seen: list[requests.Session] = []
    t = threading.Thread(target=lambda: seen.append(client.session))
    t.start()
    t.join()
    assert seen[0] is not main_session
