"""Build the candidate ID list for the catalog (milestone M1.1).

Fallback source: the TMDB daily ID export (files.tmdb.org) is blocked in this
environment, so candidates come from `/discover/movie` sliced by
`primary_release_year`, with a capped number of pages per year. This avoids the
500-page (~10k film) limit of a single popularity-sorted discover query.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from apps.ingest.client import TMDBClient, TMDBError

MAX_DISCOVER_PAGE = 500
DEFAULT_OUT_DIR = Path("data/interim")
SOURCE = "discover_year"
STATS_SOURCE = "discover_year_fallback"

ROW_COLUMNS = [
    "movie_id",
    "title",
    "release_date",
    "release_year",
    "original_language",
    "popularity",
    "vote_count",
    "adult",
    "video",
]


class RequestCounter:
    """Wraps a client and counts `.get` calls (including failed ones)."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.requests = 0

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.requests += 1
        result: dict[str, Any] = self.client.get(path, params)
        return result


def discover_year(
    client: Any,
    year: int,
    pages_per_year: int,
    min_votes: int,
    language: str,
) -> tuple[list[dict[str, Any]], int, list[int]]:
    """Fetch discover pages for one release year, most-voted films first.

    Returns (rows, pages_fetched, failed_pages). A TMDBError records the page as
    failed and stops this year.
    """
    rows: list[dict[str, Any]] = []
    failed: list[int] = []
    pages_fetched = 0
    limit = min(pages_per_year, MAX_DISCOVER_PAGE)
    page = 1
    while page <= limit:
        params = {
            "primary_release_year": year,
            "sort_by": "vote_count.desc",
            "vote_count.gte": min_votes,
            "include_adult": "false",
            "include_video": "false",
            "language": language,
            "page": page,
        }
        try:
            data = client.get("/discover/movie", params)
        except TMDBError:
            failed.append(page)
            break
        pages_fetched += 1
        for item in data.get("results", []):
            rows.append(
                {
                    "movie_id": item["id"],
                    "title": item.get("title"),
                    "release_date": item.get("release_date"),
                    "release_year": year,
                    "original_language": item.get("original_language"),
                    "popularity": item.get("popularity"),
                    "vote_count": item.get("vote_count"),
                    "adult": item.get("adult"),
                    "video": item.get("video"),
                }
            )
        limit = min(limit, int(data.get("total_pages", 0)))
        page += 1
    return rows, pages_fetched, failed


def top_popular(client: Any, pages: int, language: str) -> pd.DataFrame:
    """Top films by popularity: (movie_id, popularity_rank), rank 1-based."""
    ids: list[int] = []
    seen: set[int] = set()
    limit = min(pages, MAX_DISCOVER_PAGE)
    page = 1
    while page <= limit:
        params = {
            "sort_by": "popularity.desc",
            "include_adult": "false",
            "language": language,
            "page": page,
        }
        try:
            data = client.get("/discover/movie", params)
        except TMDBError as exc:
            print(f"top_popular: stopped at page {page}: {exc}")
            break
        for item in data.get("results", []):
            movie_id = int(item["id"])
            if movie_id not in seen:
                seen.add(movie_id)
                ids.append(movie_id)
        limit = min(limit, int(data.get("total_pages", 0)))
        page += 1
    return pd.DataFrame(
        {
            "movie_id": pd.Series(ids, dtype="int64"),
            "popularity_rank": pd.Series(range(1, len(ids) + 1), dtype="int64"),
        }
    )


def _log_step(counts: list[dict[str, Any]], step: str, before: int, after: int) -> None:
    print(f"filter {step}: {before} -> {after} (removed {before - after})")
    counts.append({"step": step, "before": before, "after": after})


def apply_filters(
    df: pd.DataFrame, pop_floor: float
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Dedupe and drop junk, logging counts before and after each step."""
    counts: list[dict[str, Any]] = []

    before = len(df)
    df = df.drop_duplicates(subset="movie_id", keep="first")
    _log_step(counts, "dedupe_movie_id", before, len(df))

    before = len(df)
    df = df[~df["adult"].fillna(False).astype(bool)]
    _log_step(counts, "drop_adult", before, len(df))

    before = len(df)
    df = df[~df["video"].fillna(False).astype(bool)]
    _log_step(counts, "drop_video", before, len(df))

    before = len(df)
    df = df[df["popularity"].fillna(0.0) >= pop_floor]
    _log_step(counts, "drop_popularity_below_floor", before, len(df))

    return df.reset_index(drop=True), counts


def build_candidates(
    client: Any,
    year_from: int,
    year_to: int,
    pages_per_year: int,
    min_votes: int,
    pop_floor: float,
    language: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch every year, apply the filters, return (candidates, stats)."""
    started = time.monotonic()
    counter = RequestCounter(client)
    all_rows: list[dict[str, Any]] = []
    pages_requested = 0
    failed_pages: list[list[int]] = []

    for decade in range(year_from // 10 * 10, year_to + 1, 10):
        decade_rows = 0
        for year in range(max(decade, year_from), min(decade + 9, year_to) + 1):
            rows, fetched, failed = discover_year(
                counter, year, pages_per_year, min_votes, language
            )
            all_rows.extend(rows)
            decade_rows += len(rows)
            pages_requested += fetched + len(failed)
            failed_pages.extend([year, p] for p in failed)
        print(f"{decade}s: {decade_rows} rows, {len(failed_pages)} failed pages so far")

    raw = pd.DataFrame(all_rows, columns=ROW_COLUMNS)
    print(f"fetched rows: {len(raw)}")
    candidates, filter_counts = apply_filters(raw, pop_floor)
    candidates["source"] = SOURCE

    decades = (candidates["release_year"] // 10 * 10).astype(int)
    per_decade = {
        str(d): int(n) for d, n in decades.value_counts().sort_index().items()
    }
    stats: dict[str, Any] = {
        "source": STATS_SOURCE,
        "export_blocked": True,
        "year_from": year_from,
        "year_to": year_to,
        "pages_per_year": pages_per_year,
        "min_votes": min_votes,
        "pop_floor": pop_floor,
        "rows_fetched": len(raw),
        "filters": filter_counts,
        "candidates": len(candidates),
        "candidates_per_decade": per_decade,
        "pages_requested": pages_requested,
        "failed_pages": failed_pages,
        "total_requests": counter.requests,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    return candidates, stats


def write_outputs(
    out_dir: Path,
    candidates: pd.DataFrame,
    popular: pd.DataFrame,
    stats: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(out_dir / "candidate_ids.parquet", index=False)
    popular.to_parquet(out_dir / "top_popular_ids.parquet", index=False)
    (out_dir / "candidate_ids_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build candidate movie IDs via /discover/movie sliced by year "
        "(fallback: the TMDB ID export is blocked)."
    )
    parser.add_argument("--year-from", type=int, default=1920)
    parser.add_argument("--year-to", type=int, default=2026)
    parser.add_argument("--pages-per-year", type=int, default=25)
    parser.add_argument("--min-votes", type=int, default=20)
    parser.add_argument("--pop-floor", type=float, default=0.0)
    parser.add_argument("--top-popular-pages", type=int, default=500)
    parser.add_argument("--rate", type=float, default=10.0, help="requests per second")
    parser.add_argument("--language", default="en-US")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    client = TMDBClient(rate_per_sec=args.rate)

    candidates, stats = build_candidates(
        client,
        args.year_from,
        args.year_to,
        args.pages_per_year,
        args.min_votes,
        args.pop_floor,
        args.language,
    )
    counter = RequestCounter(client)
    popular = top_popular(counter, args.top_popular_pages, args.language)
    stats["top_popular_ids"] = len(popular)
    stats["top_popular_requests"] = counter.requests
    stats["total_requests"] += counter.requests
    print(f"top popular ids: {len(popular)}")

    write_outputs(args.out_dir, candidates, popular, stats)
    print(f"wrote {len(candidates)} candidates to {args.out_dir}")


if __name__ == "__main__":
    main()
