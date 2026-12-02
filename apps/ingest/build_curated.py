from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pandera import DataFrameSchema
from rich.console import Console

from apps.ingest import schemas
from apps.ingest.manifest import MOVIE_ENDPOINT
from apps.ingest.normalize import (
    dedupe_collections,
    normalize_collection,
    normalize_movie,
    normalize_movie_cast,
    normalize_movie_certifications,
    normalize_movie_collection,
    normalize_movie_companies,
    normalize_movie_countries,
    normalize_movie_crew,
    normalize_movie_genres,
    normalize_movie_keywords,
    normalize_movie_languages,
)
from apps.ingest.schemas import check_referential, validate_dataframe

console = Console()

PROGRESS_EVERY = 5_000

PROVENANCE_SOURCE = "tmdb"

# Single source of truth for the curated tables (order is the write order).
CURATED_TABLES: tuple[str, ...] = (
    "movies",
    "movie_genres",
    "movie_keywords",
    "movie_cast",
    "movie_crew",
    "collections",
    "movie_collection",
    "movie_countries",
    "movie_companies",
    "movie_languages",
    "movie_certifications",
)

# Per-movie normalizers for tables that are a flat list of rows per movie.
# `movies` (one row) and `collections` (deduped afterwards) are handled apart.
ROW_NORMALIZERS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {
    "movie_genres": normalize_movie_genres,
    "movie_keywords": normalize_movie_keywords,
    "movie_cast": normalize_movie_cast,
    "movie_crew": normalize_movie_crew,
    "collections": normalize_collection,
    "movie_collection": normalize_movie_collection,
    "movie_countries": normalize_movie_countries,
    "movie_companies": normalize_movie_companies,
    "movie_languages": normalize_movie_languages,
    "movie_certifications": normalize_movie_certifications,
}


def table_columns(table_name: str) -> list[str]:
    """Column names of a curated table, taken from its Pandera schema."""
    schema: DataFrameSchema = getattr(schemas, f"{table_name}_schema")
    return list(schema.columns)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def to_dataframe(rows: list[dict[str, Any]], table_name: str) -> pd.DataFrame:
    """One DataFrame per table; empty tables keep the schema's columns."""
    return pd.DataFrame(rows, columns=table_columns(table_name))


def parse_ingest_date(path: Path) -> date | None:
    prefix = "ingest_date="
    dirname = path.parent.name

    if not dirname.startswith(prefix):
        return None

    try:
        return date.fromisoformat(dirname[len(prefix) :])
    except ValueError:
        return None


def select_latest_files(paths: Iterable[Path]) -> list[Path]:
    """Keep one raw file per movie_id (the filename stem): the latest ingest_date."""
    latest: dict[str, tuple[date, Path]] = {}

    for path in paths:
        ingest_date = parse_ingest_date(path)

        if ingest_date is None:
            console.print(
                f"[yellow]Ignoring file with unparseable ingest_date: {path}[/yellow]"
            )
            continue

        current = latest.get(path.stem)
        if current is None or ingest_date > current[0]:
            latest[path.stem] = (ingest_date, path)

    return sorted(path for _, path in latest.values())


def ok_fetched_at(manifest_path: Path) -> dict[int, str]:
    """movie_id -> fetched_at of the latest ok movie-details record.

    `load_manifest` keeps only the latest record per key, so a later failed
    fetch would hide the earlier ok one. The manifest is append-only, so the
    last ok line per movie is the latest ok record. Malformed lines are skipped.
    """
    latest: dict[int, str] = {}
    if not manifest_path.exists():
        return latest
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                if record["status"] != "ok" or record["endpoint"] != MOVIE_ENDPOINT:
                    continue
                latest[int(record["movie_id"])] = str(record["fetched_at"])
            except (ValueError, KeyError, TypeError):
                continue
    return latest


def build_curated(
    raw_dir: Path, out_dir: Path, manifest_path: Path | None = None
) -> dict[str, int]:
    if manifest_path is None:
        manifest_path = raw_dir.parent / "_manifest.jsonl"
    fetched_by_movie = ok_fetched_at(manifest_path)
    fallbacks = 0

    movie_files = select_latest_files(raw_dir.glob("ingest_date=*/*.json"))

    if not movie_files:
        raise RuntimeError(
            "No raw movie JSON files found. Run `pixi run ingest-small` first."
        )

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in CURATED_TABLES}

    for i, path in enumerate(movie_files, start=1):
        movie = read_json(path)

        fetched_at = fetched_by_movie.get(int(path.stem))
        if fetched_at is None:
            # No ok manifest record: fall back to the file's ingest date.
            fallbacks += 1
            ingest_date = path.parent.name.removeprefix("ingest_date=")
            fetched_at = f"{ingest_date}T00:00:00+00:00"
        provenance = {
            "source": PROVENANCE_SOURCE,
            "fetched_at": fetched_at,
            "endpoint": MOVIE_ENDPOINT,
        }

        movie_row = normalize_movie(movie)
        movie_row.update(provenance)
        rows["movies"].append(movie_row)
        for table_name, normalizer in ROW_NORMALIZERS.items():
            new_rows = normalizer(movie)
            for row in new_rows:
                row.update(provenance)
            rows[table_name].extend(new_rows)

        if i % PROGRESS_EVERY == 0:
            console.print(f"Normalized {i}/{len(movie_files)} files")

    # Rows already carry the provenance of the movie they came from, so the
    # first-wins dedupe keeps the fetched_at of the first movie too.
    rows["collections"] = dedupe_collections(rows["collections"])

    if fallbacks:
        console.print(
            f"[yellow]{fallbacks}/{len(movie_files)} movies had no ok manifest "
            "record; fetched_at fell back to the ingest date[/yellow]"
        )

    frames = {
        name: validate_dataframe(to_dataframe(rows[name], name), table_name=name)
        for name in CURATED_TABLES
    }

    violations = check_referential(frames)
    if violations:
        raise RuntimeError(
            "Referential check failed:\n" + "\n".join(f"- {v}" for v in violations)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)

    return {name: len(df) for name, df in frames.items()}


def main() -> None:
    out_dir = Path("data/curated")
    counts = build_curated(Path("data/raw/tmdb/movie"), out_dir)

    console.print(f"[green]Curated Parquet tables written to {out_dir}[/green]")
    for table_name, count in counts.items():
        console.print(f"{table_name}: {count}")


if __name__ == "__main__":
    main()
