from __future__ import annotations

import argparse
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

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


@dataclass
class FetchSummary:
    requested: int = 0
    fetched: int = 0
    skipped: int = 0
    failed: int = 0
    detail_calls: int = 0
    elapsed_seconds: float = 0.0
    failed_ids: list[int] = field(default_factory=list)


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
) -> FetchSummary:
    """Fetch movie details for the given IDs, recording each request in the manifest.

    Default: fetch IDs that are neither ok nor failed in the manifest.
    refresh: fetch every given ID.
    retry_failed: fetch only the IDs whose latest manifest status is failed.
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

    items = track(to_fetch) if show_progress else to_fetch
    for movie_id in items:
        summary.detail_calls += 1
        try:
            details = client.movie_details(movie_id, language=language)
        except TMDBError as exc:
            append_record(manifest, movie_id, "failed", error=str(exc))
            summary.failed += 1
            summary.failed_ids.append(movie_id)
            continue
        # Raw file first, manifest line second: an "ok" record always has a file.
        write_json(
            details,
            entity="movie",
            item_id=movie_id,
            ingest_date=ingest_date,
            raw_dir=raw_dir,
        )
        append_record(manifest, movie_id, "ok")
        summary.fetched += 1

    summary.elapsed_seconds = time.monotonic() - started
    return summary


def run_ingest(
    pages: int,
    ingest_date: str,
    refresh: bool = False,
    retry_failed: bool = False,
    rate_per_sec: float | None = None,
    language: str = "en-US",
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> FetchSummary:
    client = TMDBClient(rate_per_sec=rate_per_sec)
    manifest = raw_dir / "_manifest.jsonl"

    movie_ids: list[int] = []

    console.print(f"[bold]Fetching {pages} discover pages...[/bold]")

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

    unique_movie_ids = sorted(set(movie_ids))

    console.print(
        f"[bold]Fetching details ({len(unique_movie_ids)} movies listed)...[/bold]"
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
    )

    print_summary(summary, manifest)
    return summary


def print_summary(summary: FetchSummary, manifest: Path) -> None:
    console.print("[green]Done.[/green]")
    console.print(
        f"fetched={summary.fetched} skipped={summary.skipped} failed={summary.failed} "
        f"detail_calls={summary.detail_calls} elapsed={summary.elapsed_seconds:.1f}s"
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
    )


if __name__ == "__main__":
    main()
