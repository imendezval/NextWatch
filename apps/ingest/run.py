from __future__ import annotations

import argparse
import json
import time
from collections.abc import Generator, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.progress import track

from apps.ingest.client import TMDBClient, TMDBError
from apps.ingest.manifest import (
    append_record,
    failed_ids,
    fetched_ids,
    load_manifest,
)
from apps.ingest.writer import DEFAULT_RAW_DIR, write_json

console = Console()

MAX_FAILED_SHOWN = 20
# Above this many IDs, log a console line every LOG_EVERY completed requests
# instead of showing a rich progress bar.
LOG_EVERY = 1000
# In-flight futures per worker (sliding window), so 35k futures are never queued.
WINDOW_PER_WORKER = 4
LAST_RUN_NAME = "_last_run.json"


@dataclass
class FetchSummary:
    requested: int = 0
    fetched: int = 0
    skipped: int = 0
    failed: int = 0
    detail_calls: int = 0
    elapsed_seconds: float = 0.0
    failed_ids: list[int] = field(default_factory=list)

    @property
    def req_per_sec(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.detail_calls / self.elapsed_seconds


def _call(client: Any, movie_id: int, language: str) -> dict[str, Any] | TMDBError:
    try:
        result: dict[str, Any] = client.movie_details(movie_id, language=language)
    except TMDBError as exc:
        return exc
    return result


def _iter_results(
    client: Any, ids: list[int], language: str, workers: int
) -> Generator[tuple[int, dict[str, Any] | TMDBError]]:
    """Yield (movie_id, details-or-TMDBError) as requests complete.

    With workers > 1 the requests run in a thread pool, kept to a bounded
    sliding window of in-flight futures. Results are yielded to the caller's
    thread, so all file/manifest writes stay single-threaded.
    """
    if workers <= 1:
        for movie_id in ids:
            yield movie_id, _call(client, movie_id, language)
        return

    window = workers * WINDOW_PER_WORKER
    todo = iter(ids)
    pending: dict[Future[dict[str, Any] | TMDBError], int] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(pending) < window:
                    next_id = next(todo, None)
                    if next_id is None:
                        break
                    pending[pool.submit(_call, client, next_id, language)] = next_id
                if not pending:
                    return
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    movie_id = pending.pop(future)
                    yield movie_id, future.result()
        finally:
            # On interrupt/error: drop queued work; in-flight calls just finish.
            for future in pending:
                future.cancel()


def fetch_details(
    client: Any,
    movie_ids: Iterable[int],
    ingest_date: str,
    raw_dir: Path,
    manifest: Path,
    refresh: bool = False,
    retry_failed: bool = False,
    language: str = "en-US",
    show_progress: bool = False,
    workers: int = 1,
) -> FetchSummary:
    """Fetch movie details for the given IDs, recording each request in the manifest.

    Default: fetch IDs that are neither ok nor failed in the manifest.
    refresh: fetch every given ID.
    retry_failed: fetch only the IDs whose latest manifest status is failed.
    workers: concurrent requests (the client's rate limit still applies). Raw
    files and manifest lines are only ever written from the calling thread.
    """
    started = time.monotonic()
    state = load_manifest(manifest)

    if retry_failed:
        universe = sorted(failed_ids(state))
        to_fetch = universe
    else:
        universe = list(dict.fromkeys(int(i) for i in movie_ids))
        if refresh:
            to_fetch = universe
        else:
            done = fetched_ids(state) | failed_ids(state)
            to_fetch = [i for i in universe if i not in done]

    summary = FetchSummary(requested=len(universe))
    summary.skipped = len(universe) - len(to_fetch)

    total = len(to_fetch)
    log_lines = total > LOG_EVERY
    stream = _iter_results(client, to_fetch, language, workers)
    results: Iterable[tuple[int, dict[str, Any] | TMDBError]] = stream
    if show_progress and not log_lines:
        results = track(stream, total=total)
    try:
        for count, (movie_id, outcome) in enumerate(results, start=1):
            summary.detail_calls += 1
            if isinstance(outcome, TMDBError):
                append_record(manifest, movie_id, "failed", error=str(outcome))
                summary.failed += 1
                summary.failed_ids.append(movie_id)
            else:
                # Raw file first, manifest line second: "ok" always has a file.
                write_json(
                    outcome,
                    entity="movie",
                    item_id=movie_id,
                    ingest_date=ingest_date,
                    raw_dir=raw_dir,
                )
                append_record(manifest, movie_id, "ok")
                summary.fetched += 1
            if log_lines and count % LOG_EVERY == 0:
                elapsed = time.monotonic() - started
                rate = count / elapsed if elapsed > 0 else 0.0
                eta = (total - count) / rate if rate > 0 else 0.0
                console.print(
                    f"progress {count}/{total} failed={summary.failed} "
                    f"{rate:.1f} req/s eta={eta / 60:.1f}min"
                )
    finally:
        # Stop the pool generator promptly (cancels queued futures) on interrupt.
        stream.close()

    summary.elapsed_seconds = time.monotonic() - started
    return summary


def read_ids_file(path: Path) -> list[int]:
    """Read `movie_id` from a Parquet file; deduped, first-seen order kept."""
    frame = pd.read_parquet(path, columns=["movie_id"])
    return list(dict.fromkeys(int(i) for i in frame["movie_id"].dropna()))


def discover_ids(
    client: Any, pages: int, ingest_date: str, raw_dir: Path, language: str
) -> list[int]:
    console.print(f"[bold]Fetching {pages} discover pages...[/bold]")
    movie_ids: list[int] = []
    for page in range(1, pages + 1):
        payload = client.discover_movies(page=page, language=language)
        write_json(
            payload,
            entity="discover_movie",
            item_id=f"page_{page}",
            ingest_date=ingest_date,
            raw_dir=raw_dir,
        )
        for movie in payload.get("results", []):
            movie_id = movie.get("id")
            if movie_id is not None:
                movie_ids.append(int(movie_id))
    return sorted(set(movie_ids))


def write_last_run(
    summary: FetchSummary, raw_dir: Path, started_at: str, mode: str, workers: int
) -> Path:
    record = {
        "requested": summary.requested,
        "fetched": summary.fetched,
        "skipped": summary.skipped,
        "failed": summary.failed,
        "detail_calls": summary.detail_calls,
        "elapsed_seconds": round(summary.elapsed_seconds, 3),
        "req_per_sec": round(summary.req_per_sec, 3),
        "started_at": started_at,
        "mode": mode,
        "workers": workers,
    }
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / LAST_RUN_NAME
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def run_ingest(
    pages: int,
    ingest_date: str,
    refresh: bool = False,
    retry_failed: bool = False,
    rate_per_sec: float | None = None,
    language: str = "en-US",
    raw_dir: Path = DEFAULT_RAW_DIR,
    ids_file: Path | None = None,
    workers: int = 1,
) -> FetchSummary:
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    client = TMDBClient(rate_per_sec=rate_per_sec)
    manifest = raw_dir / "_manifest.jsonl"

    if ids_file is not None:
        unique_movie_ids = read_ids_file(ids_file)
        console.print(f"[bold]Read {len(unique_movie_ids)} IDs from {ids_file}[/bold]")
    else:
        unique_movie_ids = discover_ids(client, pages, ingest_date, raw_dir, language)

    console.print(
        f"[bold]Fetching details ({len(unique_movie_ids)} movies listed, "
        f"{workers} workers)...[/bold]"
    )

    summary = fetch_details(
        client,
        unique_movie_ids,
        ingest_date=ingest_date,
        raw_dir=raw_dir,
        manifest=manifest,
        refresh=refresh,
        retry_failed=retry_failed,
        language=language,
        show_progress=True,
        workers=workers,
    )

    mode = "retry_failed" if retry_failed else "refresh" if refresh else "default"
    write_last_run(summary, raw_dir, started_at, mode, workers)
    print_summary(summary, manifest)
    return summary


def print_summary(summary: FetchSummary, manifest: Path) -> None:
    console.print("[green]Done.[/green]")
    console.print(
        f"fetched={summary.fetched} skipped={summary.skipped} failed={summary.failed} "
        f"detail_calls={summary.detail_calls} elapsed={summary.elapsed_seconds:.1f}s "
        f"req_per_sec={summary.req_per_sec:.2f}"
    )
    if summary.failed_ids:
        shown = summary.failed_ids[:MAX_FAILED_SHOWN]
        more = len(summary.failed_ids) - len(shown)
        suffix = f" (+{more} more)" if more > 0 else ""
        console.print(f"[red]Failed IDs:[/red] {', '.join(map(str, shown))}{suffix}")
        console.print("Re-run with --retry-failed to try them again.")
    console.print(f"Manifest: {manifest}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--date", type=str, default=date.today().isoformat())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="re-fetch all listed movies even if already fetched",
    )
    mode.add_argument(
        "--retry-failed",
        action="store_true",
        help="fetch only the movies whose last attempt failed",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        help="requests per second (default: TMDB_READ_RATE_PER_SEC or 10)",
    )
    parser.add_argument("--language", type=str, default="en-US")
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Parquet file with a movie_id column; skips discover pages",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="concurrent detail requests (the --rate limit is still global)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    run_ingest(
        pages=args.pages,
        ingest_date=args.date,
        refresh=args.refresh,
        retry_failed=args.retry_failed,
        rate_per_sec=args.rate,
        language=args.language,
        ids_file=args.ids_file,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
