from __future__ import annotations

import os
import threading
import time
from typing import Any

import requests
from dotenv import load_dotenv

DEFAULT_RATE_PER_SEC = 10.0
MAX_BACKOFF_SECONDS = 30.0
MAX_RETRY_AFTER_SECONDS = 60.0
REQUEST_TIMEOUT_SECONDS = 30


class TMDBError(Exception):
    """A failed TMDB request.

    The message only ever contains the status code and the request path, never
    the full URL, query string, headers or token. `status_code` is None when no
    HTTP response was received (connection error or timeout).
    """

    def __init__(self, status_code: int | None, path: str, reason: str = "") -> None:
        self.status_code = status_code
        self.path = path
        status = "no response" if status_code is None else f"status {status_code}"
        message = f"TMDB request failed ({status}) for {path}"
        if reason:
            message += f": {reason}"
        super().__init__(message)


class TMDBClient:
    def __init__(
        self,
        rate_per_sec: float | None = None,
        max_retries: int = 5,
        session: requests.Session | None = None,
    ) -> None:
        load_dotenv()

        # Optional: a proxy may inject auth, so a missing token is not an error.
        self._token = os.getenv("TMDB_READ_ACCESS_TOKEN") or None

        self.base_url = "https://api.themoviedb.org/3"
        if rate_per_sec is None:
            rate_per_sec = float(
                os.getenv("TMDB_READ_RATE_PER_SEC", str(DEFAULT_RATE_PER_SEC))
            )
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self.rate_per_sec = rate_per_sec
        self.min_interval = 1.0 / rate_per_sec
        # Number of retries after the first attempt.
        self.max_retries = max_retries
        # An injected session (tests) is shared; otherwise each thread lazily
        # gets its own, since requests.Session is not safe for concurrent use.
        self._injected_session = session
        self._local = threading.local()
        self._throttle_lock = threading.Lock()
        self._next_slot: float | None = None

    @property
    def session(self) -> requests.Session:
        if self._injected_session is not None:
            return self._injected_session
        session: requests.Session | None = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _throttle(self) -> None:
        """Enforce a minimum interval between request starts, across threads.

        The next start slot is reserved under the lock; the sleep happens
        outside it so other threads can reserve their own later slots.
        """
        with self._throttle_lock:
            now = time.monotonic()
            start = now if self._next_slot is None else max(now, self._next_slot)
            self._next_slot = start + self.min_interval
            wait = start - now
        if wait > 0:
            time.sleep(wait)

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(MAX_BACKOFF_SECONDS, float(2**attempt))

    @staticmethod
    def _retry_after(response: requests.Response) -> float | None:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            seconds = int(str(raw).strip())
        except ValueError:
            return None
        return min(MAX_RETRY_AFTER_SECONDS, float(max(0, seconds)))

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        attempt = 0
        while True:
            self._throttle()
            delay: float
            try:
                response = self.session.get(
                    f"{self.base_url}{path}",
                    params=dict(params) if params else {},
                    headers=headers,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.RequestException as exc:
                # Do not chain: the original message can contain the full URL.
                if attempt >= self.max_retries:
                    raise TMDBError(None, path, type(exc).__name__) from None
                delay = self._backoff(attempt)
            else:
                status = response.status_code
                if status == 200:
                    result: dict[str, Any] = response.json()
                    return result
                if status == 429:
                    if attempt >= self.max_retries:
                        raise TMDBError(status, path)
                    retry_after = self._retry_after(response)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else self._backoff(attempt)
                    )
                elif status >= 500:
                    if attempt >= self.max_retries:
                        raise TMDBError(status, path)
                    delay = self._backoff(attempt)
                else:
                    # Other 4xx (and anything unexpected): fail fast.
                    raise TMDBError(status, path)

            time.sleep(delay)
            attempt += 1

    def discover_movies(self, page: int = 1, language: str = "en-US") -> dict[str, Any]:
        return self.get(
            "/discover/movie",
            params={
                "page": page,
                "sort_by": "popularity.desc",
                "include_adult": "false",
                "language": language,
            },
        )

    def movie_details(self, movie_id: int, language: str = "en-US") -> dict[str, Any]:
        return self.get(
            f"/movie/{movie_id}",
            params={
                "language": language,
                "append_to_response": "credits,keywords,release_dates",
            },
        )
