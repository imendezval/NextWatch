from __future__ import annotations

import pandas as pd
from pandera import Check, Column, DataFrameSchema

PROVENANCE_COLUMNS: tuple[str, ...] = ("source", "fetched_at", "endpoint")


def _provenance() -> dict[str, Column]:
    """Provenance columns carried by every curated table (licence-readiness)."""
    return {
        "source": Column(str, nullable=False, checks=Check.isin(["tmdb"])),
        "fetched_at": Column(str, nullable=False),
        "endpoint": Column(str, nullable=False),
    }


movies_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False, unique=True),
        "title": Column(str, nullable=True),
        "original_title": Column(str, nullable=True),
        "overview": Column(str, nullable=True),
        "release_date": Column(str, nullable=True),
        "runtime": Column(float, nullable=True, checks=Check.ge(0)),
        "budget": Column(float, nullable=True, checks=Check.ge(0)),
        "revenue": Column(float, nullable=True, checks=Check.ge(0)),
        "popularity": Column(float, nullable=True, checks=Check.ge(0)),
        "vote_average": Column(float, nullable=True, checks=Check.in_range(0, 10)),
        "vote_count": Column(float, nullable=True, checks=Check.ge(0)),
        "adult": Column(bool, nullable=True),
        "original_language": Column(str, nullable=True),
        "status": Column(str, nullable=True),
        "tagline": Column(str, nullable=True),
        "homepage": Column(str, nullable=True),
        "imdb_id": Column(str, nullable=True),
        "poster_path": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
)


movie_genres_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "genre_id": Column(int, nullable=False),
        "genre_name": Column(str, nullable=False),
        **_provenance(),
    },
    coerce=True,
)


movie_keywords_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "keyword_id": Column(int, nullable=False),
        "keyword_name": Column(str, nullable=False),
        **_provenance(),
    },
    coerce=True,
)


movie_cast_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "person_id": Column(int, nullable=False),
        "name": Column(str, nullable=False),
        "character": Column(str, nullable=True),
        "cast_order": Column(float, nullable=True),
        "known_for_department": Column(str, nullable=True),
        "gender": Column(float, nullable=True),
        "popularity": Column(float, nullable=True),
        **_provenance(),
    },
    coerce=True,
)


movie_crew_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "person_id": Column(int, nullable=False),
        "name": Column(str, nullable=False),
        "job": Column(str, nullable=True),
        "department": Column(str, nullable=True),
        "known_for_department": Column(str, nullable=True),
        "gender": Column(float, nullable=True),
        "popularity": Column(float, nullable=True),
        **_provenance(),
    },
    coerce=True,
)


collections_schema = DataFrameSchema(
    {
        "collection_id": Column(int, nullable=False, unique=True),
        "name": Column(str, nullable=False),
        "poster_path": Column(str, nullable=True),
        "backdrop_path": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
)


movie_collection_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "collection_id": Column(int, nullable=False),
        **_provenance(),
    },
    coerce=True,
    unique=["movie_id"],
)


movie_countries_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "iso_3166_1": Column(str, nullable=False),
        "name": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
    unique=["movie_id", "iso_3166_1"],
)


movie_companies_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "company_id": Column(int, nullable=False),
        "name": Column(str, nullable=True),
        "origin_country": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
    unique=["movie_id", "company_id"],
)


movie_languages_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "iso_639_1": Column(str, nullable=False),
        "english_name": Column(str, nullable=True),
        "name": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
    unique=["movie_id", "iso_639_1"],
)


movie_certifications_schema = DataFrameSchema(
    {
        "movie_id": Column(int, nullable=False),
        "iso_3166_1": Column(str, nullable=False),
        "certification": Column(str, nullable=False),
        "release_type": Column("Int64", nullable=True, checks=Check.in_range(1, 6)),
        "release_date": Column(str, nullable=True),
        "iso_639_1": Column(str, nullable=True),
        "note": Column(str, nullable=True),
        **_provenance(),
    },
    coerce=True,
)


LINK_TABLES = (
    "movie_genres",
    "movie_keywords",
    "movie_cast",
    "movie_crew",
    "movie_collection",
    "movie_countries",
    "movie_companies",
    "movie_languages",
    "movie_certifications",
)


def validate_dataframe(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    schemas = {
        "movies": movies_schema,
        "movie_genres": movie_genres_schema,
        "movie_keywords": movie_keywords_schema,
        "movie_cast": movie_cast_schema,
        "movie_crew": movie_crew_schema,
        "collections": collections_schema,
        "movie_collection": movie_collection_schema,
        "movie_countries": movie_countries_schema,
        "movie_companies": movie_companies_schema,
        "movie_languages": movie_languages_schema,
        "movie_certifications": movie_certifications_schema,
    }

    schema = schemas[table_name]
    return schema.validate(df, lazy=True)


def _orphan_message(table: str, column: str, orphans: pd.Series, parent: str) -> str:
    ids = sorted(orphans.unique().tolist())
    examples = ", ".join(str(i) for i in ids[:5])
    return (
        f"{table}: {len(orphans)} row(s) with {column} not in {parent} "
        f"({len(ids)} distinct, e.g. {examples})"
    )


def check_referential(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Return human-readable referential violations; an empty list means OK."""
    violations: list[str] = []

    if "movies" in tables:
        movie_ids = set(tables["movies"]["movie_id"])
        for name in LINK_TABLES:
            if name not in tables:
                continue
            ids = tables[name]["movie_id"]
            orphans = ids[~ids.isin(movie_ids)]
            if len(orphans):
                violations.append(_orphan_message(name, "movie_id", orphans, "movies"))

    if "movie_collection" in tables and "collections" in tables:
        collection_ids = set(tables["collections"]["collection_id"])
        ids = tables["movie_collection"]["collection_id"]
        orphans = ids[~ids.isin(collection_ids)]
        if len(orphans):
            violations.append(
                _orphan_message(
                    "movie_collection", "collection_id", orphans, "collections"
                )
            )

    return violations
