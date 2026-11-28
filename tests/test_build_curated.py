from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from apps.ingest.build_curated import build_curated, select_latest_files


def write_raw(raw_dir: Path, ingest_date: str, movie: dict[str, Any]) -> Path:
    path = raw_dir / f"ingest_date={ingest_date}" / f"{movie['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(movie), encoding="utf-8")
    return path


def movie(
    movie_id: int, title: str, genres: list[tuple[int, str]], **extra: Any
) -> dict[str, Any]:
    return {
        "id": movie_id,
        "title": title,
        "genres": [{"id": gid, "name": name} for gid, name in genres],
        **extra,
    }


def test_select_latest_files_compares_dates_and_ignores_bad_dirs(
    tmp_path: Path,
) -> None:
    old = write_raw(tmp_path, "2026-01-01", movie(1, "Old", []))
    new = write_raw(tmp_path, "2026-03-01", movie(1, "New", []))
    other = write_raw(tmp_path, "2025-12-31", movie(2, "Other", []))
    bad = write_raw(tmp_path, "not-a-date", movie(3, "Bad", []))

    selected = select_latest_files([old, bad, new, other])

    assert sorted(selected) == sorted([new, other])


def test_build_curated_keeps_latest_copy_per_movie(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "curated"

    write_raw(
        raw_dir,
        "2026-01-01",
        movie(1, "Old Title", [(18, "Drama"), (35, "Comedy")], budget=0, revenue=500),
    )
    write_raw(
        raw_dir,
        "2026-03-01",
        movie(1, "New Title", [(53, "Thriller")], budget=1000, revenue=0),
    )
    write_raw(raw_dir, "2025-12-01", movie(2, "Other", [(18, "Drama")], budget=0))

    counts = build_curated(raw_dir, out_dir)

    assert counts["movies"] == 2
    assert counts["movie_genres"] == 2

    movies = pd.read_parquet(out_dir / "movies.parquet").set_index("movie_id")
    assert len(movies) == 2
    assert movies.loc[1, "title"] == "New Title"
    assert movies.loc[1, "budget"] == 1000
    assert movies["revenue"].isna().loc[1]
    assert movies["budget"].isna().loc[2]

    genres = pd.read_parquet(out_dir / "movie_genres.parquet")
    assert sorted(zip(genres["movie_id"], genres["genre_id"], strict=True)) == [
        (1, 53),
        (2, 18),
    ]
