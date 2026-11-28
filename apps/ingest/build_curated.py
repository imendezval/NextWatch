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


def build_curated(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    movie_files = select_latest_files(raw_dir.glob("ingest_date=*/*.json"))

    if not movie_files:
        raise RuntimeError(
            "No raw movie JSON files found. Run `pixi run ingest-small` first."
        )

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in CURATED_TABLES}

    for i, path in enumerate(movie_files, start=1):
        movie = read_json(path)

        rows["movies"].append(normalize_movie(movie))
        for table_name, normalizer in ROW_NORMALIZERS.items():
            rows[table_name].extend(normalizer(movie))

        if i % PROGRESS_EVERY == 0:
            console.print(f"Normalized {i}/{len(movie_files)} files")

    rows["collections"] = dedupe_collections(rows["collections"])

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
