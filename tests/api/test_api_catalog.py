from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.api.catalog import Catalog, Movie, load_catalog


def by_title(catalog: Catalog, title: str) -> Movie:
    return next(m for m in catalog.movies.values() if m.title == title)


def test_only_catalog_films_are_loaded(
    catalog: Catalog, fixture_spec: dict[str, Any]
) -> None:
    expected = sorted(m["movie_id"] for m in fixture_spec["movies"] if m["in_catalog"])
    outsiders = [m["movie_id"] for m in fixture_spec["movies"] if not m["in_catalog"]]
    assert outsiders
    assert list(catalog.ids) == expected
    assert sorted(catalog.movies) == expected
    assert not set(outsiders) & set(catalog.movies)
    assert catalog.version == "vtest-1"


def test_card_fields_and_truncation(catalog: Catalog) -> None:
    movie = by_title(catalog, "Multi Genre Epic")
    card = movie.card()
    assert set(card) == {
        "movie_id",
        "title",
        "year",
        "runtime",
        "genres",
        "director",
        "overview",
        "cast",
        "poster_url",
    }
    assert card["movie_id"] == 9001
    assert card["year"] == 1990
    assert card["runtime"] == 140
    assert card["genres"] == ["Action", "Adventure", "Comedy"]
    assert movie.genres == ("Action", "Adventure", "Comedy", "Drama", "Crime")
    assert card["cast"] == ["Lead Actor", "Second Billed", "Third Billed"]
    assert card["poster_url"] == "https://image.tmdb.org/t/p/w342/p9001.jpg"
    assert card["overview"]


def test_missing_fields_become_none(catalog: Catalog) -> None:
    movie = by_title(catalog, "Nameless Reel")
    assert movie.year is None
    assert movie.runtime is None  # 0 minutes
    assert movie.director is None
    assert movie.overview is None
    assert movie.poster_path is None
    assert movie.genres == ()
    assert movie.cast == ()
    card = movie.card()
    assert card["poster_url"] is None
    assert card["year"] is None and card["runtime"] is None and card["director"] is None
    assert card["genres"] == [] and card["cast"] == []

    silent = by_title(catalog, "Silent Short")
    assert silent.runtime is None  # NaN
    assert silent.overview is None  # empty string
    assert silent.cast == ("Only Cast",)

    assert by_title(catalog, "Bad Date").year is None


def test_director_rules(catalog: Catalog) -> None:
    assert by_title(catalog, "Reversed Cast").director == "Solo Director"
    # Three directors in the data: first two, joined; Writer/Producer rows ignored.
    assert by_title(catalog, "Multi Genre Epic").director == "Ada Quill, Bram Oakes"


def test_cast_is_top_three_by_cast_order(catalog: Catalog) -> None:
    assert by_title(catalog, "Reversed Cast").cast == (
        "Amy First",
        "Bo Second",
        "Cy Third",
    )
    assert by_title(catalog, "Multi Genre Epic").cast == (
        "Lead Actor",
        "Second Billed",
        "Third Billed",
    )


def test_collection_and_vote_count(catalog: Catalog) -> None:
    saga = by_title(catalog, "Twin Saga")
    assert saga.collection_id == 77
    assert saga.vote_count == 7000.0
    assert by_title(catalog, "Multi Genre Epic").collection_id is None


def test_movie_is_frozen(catalog: Catalog) -> None:
    movie = by_title(catalog, "Twin Saga")
    with pytest.raises(AttributeError):
        movie.title = "x"  # type: ignore[misc]


def test_multiple_catalog_versions_rejected(curated_dir: Path) -> None:
    path = curated_dir / "catalog.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.index[0], "catalog_version"] = "other"
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="catalog_version"):
        load_catalog(curated_dir)
