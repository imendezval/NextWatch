from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from apps.ingest.schemas import validate_dataframe


def provenance(n: int) -> dict[str, list[str]]:
    return {
        "source": ["tmdb"] * n,
        "fetched_at": ["2026-11-28T10:00:00+00:00"] * n,
        "endpoint": ["movie"] * n,
    }


def valid_movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_id": [550, 551],
            "title": ["Fight Club", "Other"],
            "original_title": ["Fight Club", "Other"],
            "overview": ["An insomniac office worker...", "Overview"],
            "release_date": ["1999-10-15", "2000-01-01"],
            "runtime": [139.0, 90.0],
            "budget": [63000000.0, 1000000.0],
            "revenue": [100853753.0, 2000000.0],
            "popularity": [80.0, 5.0],
            "vote_average": [8.4, 6.0],
            "vote_count": [27000.0, 100.0],
            "adult": [False, False],
            "original_language": ["en", "en"],
            "status": ["Released", "Released"],
            "tagline": ["Mischief.", None],
            "homepage": [None, None],
            "imdb_id": ["tt0137523", "tt0000001"],
            "poster_path": ["/poster.jpg", None],
            **provenance(2),
        }
    )


def valid_movie_genres() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_id": [550, 550],
            "genre_id": [18, 53],
            "genre_name": ["Drama", "Thriller"],
            **provenance(2),
        }
    )


def test_valid_movies_passes() -> None:
    result = validate_dataframe(valid_movies(), "movies")
    assert len(result) == 2


def test_duplicate_movie_id_fails() -> None:
    df = valid_movies()
    df.loc[1, "movie_id"] = 550
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movies")


def test_vote_average_above_ten_fails() -> None:
    df = valid_movies()
    df.loc[0, "vote_average"] = 11.0
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movies")


def test_negative_runtime_fails() -> None:
    df = valid_movies()
    df.loc[0, "runtime"] = -1.0
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movies")


def test_null_budget_passes() -> None:
    df = valid_movies()
    df.loc[0, "budget"] = float("nan")
    result = validate_dataframe(df, "movies")
    assert result["budget"].isna().tolist() == [True, False]


def test_valid_movie_genres_passes() -> None:
    result = validate_dataframe(valid_movie_genres(), "movie_genres")
    assert len(result) == 2


def test_null_genre_name_fails() -> None:
    df = valid_movie_genres()
    df["genre_name"] = pd.Series([None, "Thriller"], dtype=object)
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movie_genres")


@pytest.mark.parametrize("column", ["source", "fetched_at", "endpoint"])
def test_missing_provenance_column_fails(column: str) -> None:
    df = valid_movie_genres().drop(columns=[column])
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movie_genres")


@pytest.mark.parametrize("column", ["source", "fetched_at", "endpoint"])
def test_null_provenance_value_fails(column: str) -> None:
    df = valid_movie_genres()
    df[column] = pd.Series([None, df[column].iloc[1]], dtype=object)
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movie_genres")


def test_wrong_source_fails() -> None:
    df = valid_movies()
    df.loc[0, "source"] = "imdb"
    with pytest.raises(SchemaErrors):
        validate_dataframe(df, "movies")
