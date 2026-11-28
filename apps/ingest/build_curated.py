from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console

from apps.ingest.normalize import (
    normalize_movie,
    normalize_movie_cast,
    normalize_movie_crew,
    normalize_movie_genres,
    normalize_movie_keywords,
)

from apps.ingest.schemas import validate_dataframe

console = Console()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_parquet(
    rows: list[dict[str, Any]], output_path: Path, table_name: str
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)

    if df.empty:
        console.print(f"[yellow]Skipping empty table: {output_path}[/yellow]")
        return

    df = validate_dataframe(df, table_name=table_name)

    df.to_parquet(output_path, index=False)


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

    tables: dict[str, list[dict[str, Any]]] = {
        "movies": [],
        "movie_genres": [],
        "movie_keywords": [],
        "movie_cast": [],
        "movie_crew": [],
    }

    for path in movie_files:
        movie = read_json(path)

        tables["movies"].append(normalize_movie(movie))
        tables["movie_genres"].extend(normalize_movie_genres(movie))
        tables["movie_keywords"].extend(normalize_movie_keywords(movie))
        tables["movie_cast"].extend(normalize_movie_cast(movie))
        tables["movie_crew"].extend(normalize_movie_crew(movie))

    for table_name, rows in tables.items():
        write_parquet(rows, out_dir / f"{table_name}.parquet", table_name)

    return {table_name: len(rows) for table_name, rows in tables.items()}


def main() -> None:
    out_dir = Path("data/curated")
    counts = build_curated(Path("data/raw/tmdb/movie"), out_dir)

    console.print(f"[green]Curated Parquet tables written to {out_dir}[/green]")
    for table_name, count in counts.items():
        console.print(f"{table_name}: {count}")


if __name__ == "__main__":
    main()
