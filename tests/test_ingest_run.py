from __future__ import annotations

import json
from pathlib import Path

import pytest

from apps.ingest.client import TMDBError
from apps.ingest.manifest import failed_ids, fetched_ids, load_manifest
from apps.ingest.run import build_parser, fetch_details
from apps.ingest.writer import write_json

DATE = "2026-01-01"


class FakeClient:
    def __init__(self, fail: dict[int, BaseException] | None = None) -> None:
        self.fail = fail or {}
        self.called: list[int] = []

    def movie_details(self, movie_id: int, language: str = "en-US") -> dict:
        self.called.append(movie_id)
        if movie_id in self.fail:
            raise self.fail[movie_id]
        return {"id": movie_id, "title": f"Movie {movie_id}"}


def run(tmp_path: Path, client: FakeClient, ids, **kwargs):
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
