from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.ingest import run as run_module
from apps.ingest.client import TMDBError
from apps.ingest.manifest import failed_ids, fetched_ids, load_manifest
from apps.ingest.run import build_parser, fetch_details, run_ingest
from apps.ingest.writer import write_json

DATE = "2026-01-01"


class FakeClient:
    def __init__(self, fail: Mapping[int, BaseException] | None = None) -> None:
        self.fail = fail or {}
        self.called: list[int] = []

    def movie_details(self, movie_id: int, language: str = "en-US") -> dict:
        self.called.append(movie_id)
        if movie_id in self.fail:
            raise self.fail[movie_id]
        return {"id": movie_id, "title": f"Movie {movie_id}"}


def run(tmp_path: Path, client: Any, ids, **kwargs):
    raw = tmp_path / "raw"
    return fetch_details(
        client, ids, DATE, raw_dir=raw, manifest=raw / "_manifest.jsonl", **kwargs
    )


def manifest_lines(tmp_path: Path) -> list[dict]:
    path = tmp_path / "raw" / "_manifest.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_second_run_makes_no_detail_calls(tmp_path: Path) -> None:
    client = FakeClient()
    first = run(tmp_path, client, [1, 2, 3])
    assert client.called == [1, 2, 3]
    assert first.fetched == 3 and first.detail_calls == 3

    for movie_id in (1, 2, 3):
        path = tmp_path / "raw" / "movie" / f"ingest_date={DATE}" / f"{movie_id}.json"
        assert json.loads(path.read_text())["id"] == movie_id

    lines = manifest_lines(tmp_path)
    assert [r["status"] for r in lines] == ["ok"] * 3
    assert {r["endpoint"] for r in lines} == {"movie"}

    second_client = FakeClient()
    second = run(tmp_path, second_client, [1, 2, 3])
    assert second_client.called == []
    assert second.detail_calls == 0
    assert second.skipped == 3 and second.fetched == 0


def test_interrupted_run_resumes(tmp_path: Path) -> None:
    ids = [1, 2, 3, 4, 5]
    client = FakeClient(fail={3: KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, client, ids)

    state = load_manifest(tmp_path / "raw" / "_manifest.jsonl")
    assert fetched_ids(state) == {1, 2}

    resumed = FakeClient()
    summary = run(tmp_path, resumed, ids)
    assert resumed.called == [3, 4, 5]
    assert summary.skipped == 2 and summary.fetched == 3
    state = load_manifest(tmp_path / "raw" / "_manifest.jsonl")
    assert fetched_ids(state) == {1, 2, 3, 4, 5}


def test_failures_are_listed_and_retried(tmp_path: Path) -> None:
    client = FakeClient(fail={2: TMDBError(404, "/movie/2")})
    summary = run(tmp_path, client, [1, 2, 3])
    assert summary.failed == 1 and summary.failed_ids == [2]
    assert summary.fetched == 2

    state = load_manifest(tmp_path / "raw" / "_manifest.jsonl")
    assert state[(2, "movie")]["status"] == "failed"
    assert "404" in state[(2, "movie")]["error"]
    assert failed_ids(state) == {2}

    # A plain rerun does not touch the failed ID.
    again = FakeClient()
    run(tmp_path, again, [1, 2, 3])
    assert again.called == []

    # --retry-failed fetches only the failed ID, even with an empty ID list.
    retry = FakeClient()
    summary = run(tmp_path, retry, [], retry_failed=True)
    assert retry.called == [2]
    assert summary.fetched == 1 and summary.failed == 0
    state = load_manifest(tmp_path / "raw" / "_manifest.jsonl")
    assert state[(2, "movie")]["status"] == "ok"
    assert failed_ids(state) == set()


def test_refresh_refetches_everything(tmp_path: Path) -> None:
    run(tmp_path, FakeClient(), [1, 2, 3])
    client = FakeClient()
    summary = run(tmp_path, client, [1, 2, 3], refresh=True)
    assert client.called == [1, 2, 3]
    assert summary.fetched == 3 and summary.skipped == 0


def test_manifest_tolerates_truncated_last_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, FakeClient(), [1, 2])
    path = tmp_path / "raw" / "_manifest.jsonl"
    with path.open("a") as f:
        f.write('{"movie_id": 3, "endpoint": "mo')  # crash mid-write

    state = load_manifest(path)
    assert fetched_ids(state) == {1, 2}
    assert "warning" in capsys.readouterr().out

    # The next append starts on a fresh line and is readable.
    client = FakeClient()
    run(tmp_path, client, [1, 2, 3])
    assert client.called == [3]
    assert fetched_ids(load_manifest(path)) == {1, 2, 3}


def test_missing_manifest_is_empty(tmp_path: Path) -> None:
    assert load_manifest(tmp_path / "nope.jsonl") == {}


def test_refresh_and_retry_failed_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--refresh", "--retry-failed"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err

    args = build_parser().parse_args(["--rate", "5", "--language", "de-DE"])
    assert args.rate == 5.0 and args.language == "de-DE"
    assert not args.refresh and not args.retry_failed


def test_writer_is_atomic_and_keeps_layout(tmp_path: Path) -> None:
    path = write_json({"id": 7}, "movie", 7, ingest_date=DATE, raw_dir=tmp_path)
    assert path == tmp_path / "movie" / f"ingest_date={DATE}" / "7.json"
    assert json.loads(path.read_text()) == {"id": 7}
    assert [p.name for p in path.parent.iterdir()] == ["7.json"]


def test_writer_failure_leaves_no_temp_file(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        write_json({"bad": object()}, "movie", 8, ingest_date=DATE, raw_dir=tmp_path)  # type: ignore[dict-item]
    out_dir = tmp_path / "movie" / f"ingest_date={DATE}"
    assert list(out_dir.iterdir()) == []


def test_writer_default_dir_is_data_raw_tmdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = write_json({"id": 1}, "movie", 1, ingest_date=DATE)
    assert path == Path("data/raw/tmdb/movie") / f"ingest_date={DATE}" / "1.json"
    assert path.exists()


class ThreadSafeClient:
    def __init__(self, fail: Mapping[int, BaseException] | None = None) -> None:
        self.fail = fail or {}
        self.called: list[int] = []
        self.lock = threading.Lock()

    def movie_details(self, movie_id: int, language: str = "en-US") -> dict:
        with self.lock:
            self.called.append(movie_id)
        if movie_id in self.fail:
            raise self.fail[movie_id]
        return {"id": movie_id}


def test_workers_match_sequential_manifest(tmp_path: Path) -> None:
    ids = list(range(1, 51))
    bad = {7: TMDBError(404, "/movie/7"), 31: TMDBError(500, "/movie/31")}
    client = ThreadSafeClient(fail=bad)
    summary = run(tmp_path, client, ids, workers=4)

    assert sorted(client.called) == ids
    assert summary.fetched == 48 and summary.failed == 2
    assert summary.detail_calls == 50
    assert sorted(summary.failed_ids) == [7, 31]

    lines = manifest_lines(tmp_path)
    assert sorted(r["movie_id"] for r in lines) == ids  # exactly one record each
    assert {r["movie_id"] for r in lines if r["status"] == "failed"} == {7, 31}
    state = load_manifest(tmp_path / "raw" / "_manifest.jsonl")
    assert fetched_ids(state) == set(ids) - {7, 31}
    assert failed_ids(state) == {7, 31}
    for movie_id in (1, 50):
        path = tmp_path / "raw" / "movie" / f"ingest_date={DATE}" / f"{movie_id}.json"
        assert json.loads(path.read_text()) == {"id": movie_id}

    # Same outcome as the sequential run.
    seq_tmp = tmp_path / "seq"
    seq_tmp.mkdir()
    run(seq_tmp, ThreadSafeClient(fail=bad), ids, workers=1)
    seq_state = load_manifest(seq_tmp / "raw" / "_manifest.jsonl")
    assert fetched_ids(seq_state) == fetched_ids(state)
    assert failed_ids(seq_state) == failed_ids(state)

    rerun = ThreadSafeClient()
    again = run(tmp_path, rerun, ids, workers=4)
    assert rerun.called == [] and again.detail_calls == 0
    assert again.skipped == 50


def test_workers_interrupt_keeps_manifest_consistent(tmp_path: Path) -> None:
    ids = list(range(1, 41))
    client = ThreadSafeClient(fail={10: KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, client, ids, workers=4)

    path = tmp_path / "raw" / "_manifest.jsonl"
    state = load_manifest(path)
    done = fetched_ids(state)
    assert 10 not in done and len(done) < 40
    # Every recorded ok has its raw file; nothing was submitted beyond the window.
    for movie_id in done:
        raw = tmp_path / "raw" / "movie" / f"ingest_date={DATE}" / f"{movie_id}.json"
        assert raw.exists()
    assert len(client.called) <= 10 + 4 * 4 + 4

    resumed = ThreadSafeClient()
    run(tmp_path, resumed, ids, workers=4)
    assert fetched_ids(load_manifest(path)) == set(ids)


def test_window_bounds_in_flight_requests(tmp_path: Path) -> None:
    class Gauge(ThreadSafeClient):
        in_flight = 0
        peak = 0

        def movie_details(self, movie_id: int, language: str = "en-US") -> dict:
            with self.lock:
                Gauge.in_flight += 1
                Gauge.peak = max(Gauge.peak, Gauge.in_flight)
            try:
                return super().movie_details(movie_id, language)
            finally:
                with self.lock:
                    Gauge.in_flight -= 1

    run(tmp_path, Gauge(), list(range(100)), workers=3)
    assert Gauge.peak <= 3


def test_parser_ids_file_and_workers() -> None:
    args = build_parser().parse_args(["--ids-file", "x.parquet", "--workers", "6"])
    assert args.ids_file == Path("x.parquet") and args.workers == 6
    args = build_parser().parse_args([])
    assert args.ids_file is None and args.workers == 1


class NoDiscoverClient(ThreadSafeClient):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    def discover_movies(self, *args: Any, **kwargs: Any) -> dict:
        raise AssertionError("discover_movies must not be called with --ids-file")


def test_ids_file_skips_discover_and_writes_last_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids_file = tmp_path / "candidate_ids.parquet"
    pd.DataFrame({"movie_id": [30, 10, 30, 20]}).to_parquet(ids_file)
    created: list[NoDiscoverClient] = []

    def factory(*args: Any, **kwargs: Any) -> NoDiscoverClient:
        created.append(NoDiscoverClient())
        return created[0]

    monkeypatch.setattr(run_module, "TMDBClient", factory)
    raw = tmp_path / "raw"
    summary = run_ingest(
        pages=2, ingest_date=DATE, raw_dir=raw, ids_file=ids_file, workers=2
    )

    assert sorted(created[0].called) == [10, 20, 30]
    assert summary.requested == 3 and summary.fetched == 3
    assert not (raw / "discover_movie").exists()

    last = json.loads((raw / "_last_run.json").read_text())
    assert set(last) >= {
        "requested",
        "fetched",
        "skipped",
        "failed",
        "detail_calls",
        "elapsed_seconds",
        "req_per_sec",
        "started_at",
        "mode",
    }
    assert last["requested"] == 3 and last["detail_calls"] == 3
    assert last["mode"] == "default" and last["workers"] == 2


def test_large_runs_log_progress_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_module, "LOG_EVERY", 10)
    run(tmp_path, ThreadSafeClient(), list(range(25)), workers=2, show_progress=True)
    out = capsys.readouterr().out
    assert "progress 10/25" in out and "progress 20/25" in out
    assert "req/s" in out and "eta=" in out
