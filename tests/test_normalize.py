from __future__ import annotations

from apps.ingest.normalize import (
    normalize_movie,
    normalize_movie_cast,
    normalize_movie_crew,
    normalize_movie_genres,
    normalize_movie_keywords,
)


def sample_movie() -> dict:
    return {
        "id": 550,
        "title": "Fight Club",
        "original_title": "Fight Club",
        "overview": "An insomniac office worker...",
        "release_date": "1999-10-15",
        "runtime": 139,
        "budget": 63000000,
        "revenue": 100853753,
        "popularity": 80.0,
        "vote_average": 8.4,
        "vote_count": 27000,
        "adult": False,
        "original_language": "en",
        "status": "Released",
        "tagline": "Mischief. Mayhem. Soap.",
        "homepage": None,
        "imdb_id": "tt0137523",
        "genres": [
            {"id": 18, "name": "Drama"},
            {"id": 53, "name": "Thriller"},
        ],
        "keywords": {
            "keywords": [
                {"id": 825, "name": "support group"},
                {"id": 851, "name": "dual identity"},
            ]
        },
        "credits": {
            "cast": [
                {
                    "id": 819,
                    "name": "Edward Norton",
                    "character": "Narrator",
                    "order": 0,
                    "known_for_department": "Acting",
                    "gender": 2,
                    "popularity": 40.0,
                }
            ],
            "crew": [
                {
                    "id": 7467,
                    "name": "David Fincher",
                    "job": "Director",
                    "department": "Directing",
                    "known_for_department": "Directing",
                    "gender": 2,
                    "popularity": 25.0,
                }
            ],
        },
    }


def test_normalize_movie() -> None:
    row = normalize_movie(sample_movie())

    assert row["movie_id"] == 550
    assert row["title"] == "Fight Club"
    assert row["runtime"] == 139
    assert row["adult"] is False


def test_normalize_movie_zero_budget_and_revenue_become_none() -> None:
    row = normalize_movie({**sample_movie(), "budget": 0, "revenue": 0})

    assert row["budget"] is None
    assert row["revenue"] is None


def test_normalize_movie_keeps_positive_budget_and_none() -> None:
    row = normalize_movie({**sample_movie(), "budget": 63000000, "revenue": None})

    assert row["budget"] == 63000000
    assert row["revenue"] is None


def test_normalize_movie_genres() -> None:
    rows = normalize_movie_genres(sample_movie())

    assert len(rows) == 2
    assert rows[0]["movie_id"] == 550
    assert rows[0]["genre_name"] == "Drama"


def test_normalize_movie_keywords() -> None:
    rows = normalize_movie_keywords(sample_movie())

    assert len(rows) == 2
    assert rows[0]["keyword_name"] == "support group"


def test_normalize_movie_cast() -> None:
    rows = normalize_movie_cast(sample_movie())

    assert len(rows) == 1
    assert rows[0]["name"] == "Edward Norton"
    assert rows[0]["cast_order"] == 0


def test_normalize_movie_crew() -> None:
    rows = normalize_movie_crew(sample_movie())

    assert len(rows) == 1
    assert rows[0]["name"] == "David Fincher"
    assert rows[0]["job"] == "Director"
