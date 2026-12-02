"""In-memory catalog: the curated films the API serves, loaded once at startup."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w342"
CARD_MAX_GENRES = 3
MAX_CAST = 3
MAX_DIRECTORS = 2


@dataclass(frozen=True)
class Movie:
    movie_id: int
    title: str
    year: int | None
    runtime: int | None
    genres: tuple[str, ...]
    director: str | None
    overview: str | None
    cast: tuple[str, ...]
    poster_path: str | None
    vote_count: float
    collection_id: int | None

    def card(self) -> dict[str, Any]:
        """Contract Card JSON (without impression_id / state)."""
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "year": self.year,
            "runtime": self.runtime,
            "genres": list(self.genres[:CARD_MAX_GENRES]),
            "director": self.director,
            "overview": self.overview,
            "cast": list(self.cast[:MAX_CAST]),
            "poster_url": f"{POSTER_BASE_URL}{self.poster_path}"
            if self.poster_path
            else None,
        }


@dataclass(frozen=True)
class Catalog:
    version: str
    ids: tuple[int, ...]
    movies: dict[int, Movie]


def _clean_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _year(release_date: object) -> int | None:
    text = _clean_str(release_date)
    if text is None or len(text) < 4 or not text[:4].isdigit():
        return None
    return int(text[:4])


def _number(value: object) -> float | None:
    if value is None or not isinstance(value, int | float) or math.isnan(value):
        return None
    return float(value)


def _runtime(value: object) -> int | None:
    minutes = _number(value)
    return int(minutes) if minutes is not None and minutes > 0 else None


def load_catalog(curated_dir: Path) -> Catalog:
    """Load catalog films with their card fields from the curated parquet files.

    DuckDB filters every table to the catalog's movie_ids, so the large crew and
    cast tables are never fully materialised. Row order inside movie_genres,
    movie_crew and movie_cast (TMDB's order) is preserved via file_row_number.
    """
    path = {
        name: str(curated_dir / f"{name}.parquet")
        for name in (
            "catalog",
            "movies",
            "movie_genres",
            "movie_crew",
            "movie_cast",
            "movie_collection",
        )
    }
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE cat AS SELECT DISTINCT movie_id FROM read_parquet(?)",
            [path["catalog"]],
        )
        versions = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT catalog_version FROM read_parquet(?) ORDER BY 1",
                [path["catalog"]],
            ).fetchall()
        ]
        if len(versions) != 1:
            raise ValueError(f"expected exactly one catalog_version, found {versions}")

        movie_rows = con.execute(
            "SELECT movie_id, title, overview, release_date, runtime, vote_count, poster_path "
            "FROM read_parquet(?) WHERE movie_id IN (SELECT movie_id FROM cat)",
            [path["movies"]],
        ).fetchall()

        genres: dict[int, list[str]] = {}
        for movie_id, name in con.execute(
            "SELECT movie_id, genre_name FROM read_parquet(?, file_row_number = true) "
            "WHERE movie_id IN (SELECT movie_id FROM cat) ORDER BY movie_id, file_row_number",
            [path["movie_genres"]],
        ).fetchall():
            genres.setdefault(movie_id, []).append(name)

        directors: dict[int, list[str]] = {}
        for movie_id, name in con.execute(
            "SELECT movie_id, name FROM read_parquet(?, file_row_number = true) "
            "WHERE job = 'Director' AND movie_id IN (SELECT movie_id FROM cat) "
            "ORDER BY movie_id, file_row_number",
            [path["movie_crew"]],
        ).fetchall():
            names = directors.setdefault(movie_id, [])
            if name not in names:
                names.append(name)

        cast: dict[int, list[str]] = {}
        for movie_id, name in con.execute(
            "SELECT movie_id, name FROM ("
            " SELECT movie_id, name, cast_order, file_row_number,"
            "  row_number() OVER (PARTITION BY movie_id ORDER BY cast_order NULLS LAST, file_row_number) AS rn"
            " FROM read_parquet(?, file_row_number = true)"
            " WHERE movie_id IN (SELECT movie_id FROM cat)"
            ") WHERE rn <= ? ORDER BY movie_id, cast_order NULLS LAST, file_row_number",
            [path["movie_cast"], MAX_CAST],
        ).fetchall():
            cast.setdefault(movie_id, []).append(name)

        collections: dict[int, int] = {
            movie_id: collection_id
            for movie_id, collection_id in con.execute(
                "SELECT movie_id, collection_id FROM read_parquet(?) WHERE movie_id IN (SELECT movie_id FROM cat)",
                [path["movie_collection"]],
            ).fetchall()
        }
    finally:
        con.close()

    movies: dict[int, Movie] = {}
    for (
        movie_id,
        title,
        overview,
        release_date,
        runtime,
        vote_count,
        poster_path,
    ) in movie_rows:
        movies[movie_id] = Movie(
            movie_id=movie_id,
            title=_clean_str(title) or "",
            year=_year(release_date),
            runtime=_runtime(runtime),
            genres=tuple(genres.get(movie_id, ())),
            director=", ".join(directors[movie_id][:MAX_DIRECTORS])
            if movie_id in directors
            else None,
            overview=_clean_str(overview),
            cast=tuple(cast.get(movie_id, ())),
            poster_path=_clean_str(poster_path),
            vote_count=_number(vote_count) or 0.0,
            collection_id=collections.get(movie_id),
        )
    return Catalog(version=versions[0], ids=tuple(sorted(movies)), movies=movies)
