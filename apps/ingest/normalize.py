from __future__ import annotations

from typing import Any


def zero_to_none(value: Any) -> Any:
    """TMDB uses 0 for an unknown budget or revenue."""
    return None if value == 0 else value


def normalize_movie(movie: dict[str, Any]) -> dict[str, Any]:
    return {
        "movie_id": movie.get("id"),
        "title": movie.get("title"),
        "original_title": movie.get("original_title"),
        "overview": movie.get("overview"),
        "release_date": movie.get("release_date") or None,
        "runtime": movie.get("runtime"),
        "budget": zero_to_none(movie.get("budget")),
        "revenue": zero_to_none(movie.get("revenue")),
        "popularity": movie.get("popularity"),
        "vote_average": movie.get("vote_average"),
        "vote_count": movie.get("vote_count"),
        "adult": movie.get("adult"),
        "original_language": movie.get("original_language"),
        "status": movie.get("status"),
        "tagline": movie.get("tagline"),
        "homepage": movie.get("homepage"),
        "imdb_id": movie.get("imdb_id"),
        "poster_path": movie.get("poster_path") or None,
    }


def normalize_movie_genres(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = []

    for genre in movie.get("genres", []):
        rows.append(
            {
                "movie_id": movie_id,
                "genre_id": genre.get("id"),
                "genre_name": genre.get("name"),
            }
        )

    return rows


def normalize_movie_keywords(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = []

    keywords_payload = movie.get("keywords", {})
    keywords = keywords_payload.get("keywords", [])

    for keyword in keywords:
        rows.append(
            {
                "movie_id": movie_id,
                "keyword_id": keyword.get("id"),
                "keyword_name": keyword.get("name"),
            }
        )

    return rows


def normalize_movie_cast(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = []

    credits = movie.get("credits", {})
    cast = credits.get("cast", [])

    for person in cast:
        rows.append(
            {
                "movie_id": movie_id,
                "person_id": person.get("id"),
                "name": person.get("name"),
                "character": person.get("character"),
                "cast_order": person.get("order"),
                "known_for_department": person.get("known_for_department"),
                "gender": person.get("gender"),
                "popularity": person.get("popularity"),
            }
        )

    return rows


def normalize_movie_crew(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = []

    credits = movie.get("credits", {})
    crew = credits.get("crew", [])

    for person in crew:
        rows.append(
            {
                "movie_id": movie_id,
                "person_id": person.get("id"),
                "name": person.get("name"),
                "job": person.get("job"),
                "department": person.get("department"),
                "known_for_department": person.get("known_for_department"),
                "gender": person.get("gender"),
                "popularity": person.get("popularity"),
            }
        )

    return rows


def _unique_by(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    """Drop rows with a missing key part, then keep the first row per key."""
    seen: set[tuple[Any, ...]] = set()
    unique = []

    for row in rows:
        key = tuple(row[k] for k in keys)
        if any(part is None for part in key) or key in seen:
            continue
        seen.add(key)
        unique.append(row)

    return unique


def normalize_collection(movie: dict[str, Any]) -> list[dict[str, Any]]:
    collection = movie.get("belongs_to_collection") or {}

    if collection.get("id") is None:
        return []

    return [
        {
            "collection_id": collection.get("id"),
            "name": collection.get("name"),
            "poster_path": collection.get("poster_path") or None,
            "backdrop_path": collection.get("backdrop_path") or None,
        }
    ]


def normalize_movie_collection(movie: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"movie_id": movie.get("id"), "collection_id": row["collection_id"]}
        for row in normalize_collection(movie)
    ]


def dedupe_collections(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Many movies share a collection; keep the first row per collection_id."""
    return _unique_by(rows, "collection_id")


def normalize_movie_countries(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = [
        {
            "movie_id": movie_id,
            "iso_3166_1": country.get("iso_3166_1"),
            "name": country.get("name"),
        }
        for country in movie.get("production_countries") or []
    ]

    return _unique_by(rows, "movie_id", "iso_3166_1")


def normalize_movie_companies(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = [
        {
            "movie_id": movie_id,
            "company_id": company.get("id"),
            "name": company.get("name"),
            "origin_country": company.get("origin_country") or None,
        }
        for company in movie.get("production_companies") or []
    ]

    return _unique_by(rows, "movie_id", "company_id")


def normalize_movie_languages(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = [
        {
            "movie_id": movie_id,
            "iso_639_1": language.get("iso_639_1"),
            "english_name": language.get("english_name"),
            "name": language.get("name"),
        }
        for language in movie.get("spoken_languages") or []
    ]

    return _unique_by(rows, "movie_id", "iso_639_1")


def normalize_movie_certifications(movie: dict[str, Any]) -> list[dict[str, Any]]:
    movie_id = movie.get("id")
    rows = []

    release_dates = movie.get("release_dates") or {}

    for country in release_dates.get("results") or []:
        for entry in country.get("release_dates") or []:
            certification = (entry.get("certification") or "").strip()
            if not certification:
                continue

            release_type = entry.get("type")
            release_date = entry.get("release_date") or ""

            rows.append(
                {
                    "movie_id": movie_id,
                    "iso_3166_1": country.get("iso_3166_1"),
                    "certification": certification,
                    "release_type": int(release_type)
                    if release_type is not None
                    else None,
                    "release_date": release_date[:10] or None,
                    "iso_639_1": entry.get("iso_639_1") or None,
                    "note": entry.get("note") or None,
                }
            )

    return rows
