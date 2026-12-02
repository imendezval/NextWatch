from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from apps.ingest.normalize import (
    dedupe_collections,
    normalize_collection,
    normalize_movie,
    normalize_movie_certifications,
    normalize_movie_collection,
    normalize_movie_companies,
    normalize_movie_countries,
    normalize_movie_languages,
)
from apps.ingest.schemas import check_referential, validate_dataframe

FIXTURES = Path(__file__).parent / "fixtures" / "m1_4"

CERT_COLUMNS = [
    "movie_id",
    "iso_3166_1",
    "certification",
    "release_type",
    "release_date",
    "iso_639_1",
    "note",
]


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text())
    return data


@pytest.fixture
def full() -> dict[str, Any]:
    return load("movie_full.json")


@pytest.fixture
def minimal() -> dict[str, Any]:
    return load("movie_minimal.json")


def test_normalize_movie_poster_path(
    full: dict[str, Any], minimal: dict[str, Any]
) -> None:
    assert normalize_movie(full)["poster_path"] == "/synthetic_poster.jpg"
    assert normalize_movie(minimal)["poster_path"] is None


def test_collection(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    assert normalize_collection(full) == [
        {
            "collection_id": 777,
            "name": "Synthetic Saga Collection",
            "poster_path": "/saga_poster.jpg",
            "backdrop_path": None,
        }
    ]
    assert normalize_collection(minimal) == []


def test_movie_collection(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    assert normalize_movie_collection(full) == [
        {"movie_id": 9001, "collection_id": 777}
    ]
    assert normalize_movie_collection(minimal) == []


def test_dedupe_collections_first_wins() -> None:
    rows = [
        {"collection_id": 1, "name": "A"},
        {"collection_id": 2, "name": "B"},
        {"collection_id": 1, "name": "A again"},
    ]
    assert dedupe_collections(rows) == rows[:2]
    assert dedupe_collections([]) == []


def test_countries(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    assert normalize_movie_countries(full) == [
        {"movie_id": 9001, "iso_3166_1": "US", "name": "United States of America"},
        {"movie_id": 9001, "iso_3166_1": "GB", "name": "United Kingdom"},
    ]
    assert normalize_movie_countries(minimal) == []


def test_companies_dedupe_and_empty_origin(
    full: dict[str, Any], minimal: dict[str, Any]
) -> None:
    rows = normalize_movie_companies(full)

    assert [r["company_id"] for r in rows] == [11, 12, 13]
    assert rows[1]["origin_country"] is None
    assert rows[0] == {
        "movie_id": 9001,
        "company_id": 11,
        "name": "Fixture Pictures",
        "origin_country": "US",
    }
    assert normalize_movie_companies(minimal) == []


def test_languages(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    rows = normalize_movie_languages(full)

    assert len(rows) == 2
    assert rows[1] == {
        "movie_id": 9001,
        "iso_639_1": "fr",
        "english_name": "French",
        "name": "Français",
    }
    assert normalize_movie_languages(minimal) == []


def test_languages_duplicate_deduped(full: dict[str, Any]) -> None:
    full["spoken_languages"].append(full["spoken_languages"][0])
    assert len(normalize_movie_languages(full)) == 2


def test_certifications(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    rows = normalize_movie_certifications(full)

    # The US entry with an empty certification is skipped.
    assert len(rows) == 2
    assert rows[0] == {
        "movie_id": 9001,
        "iso_3166_1": "US",
        "certification": "PG-13",
        "release_type": 3,
        "release_date": "2010-05-14",
        "iso_639_1": None,
        "note": None,
    }
    assert rows[1]["iso_3166_1"] == "DE"
    assert rows[1]["iso_639_1"] == "de"
    assert rows[1]["note"] == "Kinostart"
    assert all(isinstance(r["release_type"], int) for r in rows)
    assert normalize_movie_certifications(minimal) == []


def test_certifications_null_release_dates(full: dict[str, Any]) -> None:
    assert normalize_movie_certifications({**full, "release_dates": None}) == []
    assert (
        normalize_movie_certifications({**full, "release_dates": {"results": None}})
        == []
    )


def with_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Add the provenance columns build_curated attaches after normalization."""
    return df.assign(
        source="tmdb", fetched_at="2026-11-28T00:00:00+00:00", endpoint="movie"
    )


def build_tables(*movies: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {name: with_provenance(df) for name, df in build_raw_tables(*movies).items()}


def build_raw_tables(*movies: dict[str, Any]) -> dict[str, pd.DataFrame]:
    def frame(fn: Any, columns: list[str]) -> pd.DataFrame:
        rows = [row for movie in movies for row in fn(movie)]
        return pd.DataFrame(rows, columns=columns)

    collections = dedupe_collections(
        [r for m in movies for r in normalize_collection(m)]
    )
    return {
        "movies": pd.DataFrame([normalize_movie(m) for m in movies]),
        "collections": pd.DataFrame(
            collections,
            columns=["collection_id", "name", "poster_path", "backdrop_path"],
        ),
        "movie_collection": frame(
            normalize_movie_collection, ["movie_id", "collection_id"]
        ),
        "movie_countries": frame(
            normalize_movie_countries, ["movie_id", "iso_3166_1", "name"]
        ),
        "movie_companies": frame(
            normalize_movie_companies,
            ["movie_id", "company_id", "name", "origin_country"],
        ),
        "movie_languages": frame(
            normalize_movie_languages, ["movie_id", "iso_639_1", "english_name", "name"]
        ),
        "movie_certifications": frame(normalize_movie_certifications, CERT_COLUMNS),
    }


def test_schemas_accept_normalized_output(
    full: dict[str, Any], minimal: dict[str, Any]
) -> None:
    tables = build_tables(full, minimal)

    for name, df in tables.items():
        validate_dataframe(df, name)

    assert len(tables["collections"]) == 1
    assert len(tables["movie_certifications"]) == 2


def test_schemas_accept_empty_frames(minimal: dict[str, Any]) -> None:
    for name, df in build_tables(minimal).items():
        if name != "movies":
            assert len(validate_dataframe(df, name)) == 0


def test_certification_release_type_nullable(full: dict[str, Any]) -> None:
    df = build_tables(full)["movie_certifications"]
    df.loc[0, "release_type"] = None
    result = validate_dataframe(df, "movie_certifications")
    assert result["release_type"].isna().iloc[0]


@pytest.mark.parametrize(
    ("table", "columns", "rows"),
    [
        ("movie_collection", ["movie_id", "collection_id"], [(1, 10), (1, 11)]),
        (
            "movie_countries",
            ["movie_id", "iso_3166_1", "name"],
            [(1, "US", "a"), (1, "US", "b")],
        ),
        (
            "movie_companies",
            ["movie_id", "company_id", "name", "origin_country"],
            [(1, 5, "a", None), (1, 5, "b", None)],
        ),
        (
            "movie_languages",
            ["movie_id", "iso_639_1", "english_name", "name"],
            [(1, "en", "a", "a"), (1, "en", "b", "b")],
        ),
    ],
)
def test_uniqueness_violation_detected(
    table: str, columns: list[str], rows: list[tuple[Any, ...]]
) -> None:
    with pytest.raises(SchemaErrors):
        validate_dataframe(with_provenance(pd.DataFrame(rows, columns=columns)), table)


def test_duplicate_collection_id_rejected() -> None:
    df = pd.DataFrame(
        {
            "collection_id": [1, 1],
            "name": ["A", "B"],
            "poster_path": [None, None],
            "backdrop_path": [None, None],
        }
    )
    df = with_provenance(df)
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "collections")


def test_collection_name_required() -> None:
    df = pd.DataFrame(
        {
            "collection_id": [1],
            "name": [None],
            "poster_path": [None],
            "backdrop_path": [None],
        }
    )
    df = with_provenance(df)
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "collections")


def test_check_referential_clean(full: dict[str, Any], minimal: dict[str, Any]) -> None:
    assert check_referential(build_tables(full, minimal)) == []


def test_check_referential_orphan_movie_id(full: dict[str, Any]) -> None:
    tables = build_tables(full)
    tables["movie_countries"].loc[0, "movie_id"] = 424242

    violations = check_referential(tables)

    assert len(violations) == 1
    assert "movie_countries" in violations[0]
    assert "424242" in violations[0]
    assert "1 row" in violations[0]


def test_check_referential_orphan_collection_id(full: dict[str, Any]) -> None:
    tables = build_tables(full)
    tables["collections"] = tables["collections"].iloc[0:0]

    violations = check_referential(tables)

    assert len(violations) == 1
    assert "movie_collection" in violations[0]
    assert "777" in violations[0]


def test_check_referential_limits_examples_and_skips_absent_tables() -> None:
    tables = {
        "movies": pd.DataFrame({"movie_id": [1]}),
        "movie_genres": pd.DataFrame({"movie_id": list(range(100, 110))}),
    }

    violations = check_referential(tables)

    assert len(violations) == 1
    assert "10 row" in violations[0]
    assert "104" in violations[0]
    assert "105" not in violations[0]
