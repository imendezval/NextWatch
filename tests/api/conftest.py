"""Shared API test fixtures: a synthetic curated directory and the catalog loaded from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.api.catalog import Catalog, load_catalog

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "m4_2" / "catalog.json"


@pytest.fixture
def fixture_spec() -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(FIXTURE.read_text())
    return spec


@pytest.fixture
def curated_dir(tmp_path: Path, fixture_spec: dict[str, Any]) -> Path:
    films: list[dict[str, Any]] = fixture_spec["movies"]
    out = tmp_path / "curated"
    out.mkdir()

    catalog = pd.DataFrame(
        {
            "movie_id": pd.array(
                [m["movie_id"] for m in films if m["in_catalog"]], dtype="int64"
            ),
            "catalog_version": fixture_spec["catalog_version"],
            "decade": 1980,
            "lang_group": "other",
            "bucket_rank": 1,
        }
    )
    movies = pd.DataFrame(
        {
            "movie_id": pd.array([m["movie_id"] for m in films], dtype="int64"),
            "title": [m["title"] for m in films],
            "overview": [m["overview"] for m in films],
            "release_date": [m["release_date"] for m in films],
            "runtime": pd.array([m["runtime"] for m in films], dtype="float64"),
            "vote_count": pd.array([m["vote_count"] for m in films], dtype="float64"),
            "poster_path": [m["poster_path"] for m in films],
        }
    )
    genres = [
        {"movie_id": m["movie_id"], "genre_id": 1000 + i, "genre_name": g}
        for m in films
        for i, g in enumerate(m["genres"])
    ]
    # Rows from the movie that are not Director are interleaved first, to prove the job filter.
    crew = [
        {
            "movie_id": m["movie_id"],
            "person_id": 1,
            "name": name,
            "job": job,
            "department": "Crew",
        }
        for m in films
        for job, name in m["crew_extra"]
    ] + [
        {
            "movie_id": m["movie_id"],
            "person_id": 2 + i,
            "name": name,
            "job": "Director",
            "department": "Directing",
        }
        for m in films
        for i, name in enumerate(m["directors"])
    ]
    cast = [
        {
            "movie_id": m["movie_id"],
            "person_id": 100 + i,
            "name": name,
            "cast_order": float(order),
        }
        for m in films
        for i, (name, order) in enumerate(m["cast"])
    ]
    collection = [
        {"movie_id": m["movie_id"], "collection_id": m["collection_id"]}
        for m in films
        if m["collection_id"] is not None
    ]
    tables = {
        "catalog": catalog,
        "movies": movies,
        "movie_genres": pd.DataFrame(
            genres, columns=["movie_id", "genre_id", "genre_name"]
        ),
        "movie_crew": pd.DataFrame(
            crew, columns=["movie_id", "person_id", "name", "job", "department"]
        ),
        "movie_cast": pd.DataFrame(
            cast, columns=["movie_id", "person_id", "name", "cast_order"]
        ),
        "movie_collection": pd.DataFrame(
            collection, columns=["movie_id", "collection_id"]
        ),
    }
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    return out


@pytest.fixture
def catalog(curated_dir: Path) -> Catalog:
    return load_catalog(curated_dir)
