from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.ingest.build_curated import (
    CURATED_TABLES,
    ROW_NORMALIZERS,
    build_curated,
    select_latest_files,
    table_columns,
)
from apps.ingest.normalize import (
    normalize_movie_cast,
    normalize_movie_certifications,
    normalize_movie_collection,
    normalize_movie_companies,
    normalize_movie_countries,
    normalize_movie_crew,
    normalize_movie_genres,
    normalize_movie_keywords,
    normalize_movie_languages,
)
from scripts.validate_curated import validate_curated

FIXTURES = Path(__file__).parent / "fixtures" / "m1_4"

NORMALIZERS = {
    "movie_genres": normalize_movie_genres,
    "movie_keywords": normalize_movie_keywords,
    "movie_cast": normalize_movie_cast,
    "movie_crew": normalize_movie_crew,
    "movie_collection": normalize_movie_collection,
    "movie_countries": normalize_movie_countries,
    "movie_companies": normalize_movie_companies,
    "movie_languages": normalize_movie_languages,
    "movie_certifications": normalize_movie_certifications,
}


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


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def build_from_fixtures(
    tmp_path: Path, extra: list[dict[str, Any]] | None = None
) -> tuple[dict[str, int], Path, list[dict[str, Any]]]:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "curated"
    movies = [
        load_fixture("movie_full.json"),
        load_fixture("movie_minimal.json"),
        *(extra or []),
    ]
    for m in movies:
        write_raw(raw_dir, "2026-11-28", m)
    return build_curated(raw_dir, out_dir), out_dir, movies


def test_curated_tables_has_all_eleven_unique_tables() -> None:
    assert len(CURATED_TABLES) == 11
    assert len(set(CURATED_TABLES)) == 11


def test_build_curated_writes_all_tables_with_expected_counts(tmp_path: Path) -> None:
    counts, out_dir, movies = build_from_fixtures(tmp_path)

    assert set(counts) == set(CURATED_TABLES)
    for table in CURATED_TABLES:
        assert (out_dir / f"{table}.parquet").exists()
        df = pd.read_parquet(out_dir / f"{table}.parquet")
        assert list(df.columns) == table_columns(table)
        assert len(df) == counts[table]

    assert counts["movies"] == 2
    for table, normalizer in NORMALIZERS.items():
        expected = sum(len(normalizer(m)) for m in movies)
        assert counts[table] == expected, table
    assert counts["collections"] == 1
    assert counts["movie_collection"] == 1


def test_build_curated_dedupes_shared_collections(tmp_path: Path) -> None:
    full = load_fixture("movie_full.json")
    sibling = {**full, "id": 9100, "title": "Sequel"}

    counts, out_dir, _ = build_from_fixtures(tmp_path, extra=[sibling])

    assert counts["movies"] == 3
    assert counts["movie_collection"] == 2
    assert counts["collections"] == 1

    link = pd.read_parquet(out_dir / "movie_collection.parquet")
    collections = pd.read_parquet(out_dir / "collections.parquet")
    assert set(link["collection_id"]) == set(collections["collection_id"])


def test_minimal_movie_has_no_link_rows_but_files_exist(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "curated"
    write_raw(raw_dir, "2026-11-28", load_fixture("movie_minimal.json"))

    counts = build_curated(raw_dir, out_dir)

    assert counts["movies"] == 1
    for table in CURATED_TABLES:
        if table == "movies":
            continue
        assert counts[table] == 0, table
        df = pd.read_parquet(out_dir / f"{table}.parquet")
        assert df.empty
        assert list(df.columns) == table_columns(table)


def test_build_curated_raises_on_orphan_link_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad_countries(movie: dict[str, Any]) -> list[dict[str, Any]]:
        if movie.get("id") != load_fixture("movie_full.json")["id"]:
            return []
        return [{"movie_id": 424242, "iso_3166_1": "US", "name": "United States"}]

    monkeypatch.setitem(ROW_NORMALIZERS, "movie_countries", bad_countries)

    with pytest.raises(RuntimeError, match="movie_countries"):
        build_from_fixtures(tmp_path)


def test_validate_curated_passes_on_built_fixtures(tmp_path: Path) -> None:
    counts, out_dir, _ = build_from_fixtures(tmp_path)

    validated_counts, violations = validate_curated(out_dir)

    assert validated_counts == counts
    assert violations == []


def test_validate_curated_reports_orphans(tmp_path: Path) -> None:
    _, out_dir, _ = build_from_fixtures(tmp_path)
    path = out_dir / "movie_companies.parquet"
    companies = pd.read_parquet(path)
    assert len(companies) > 0
    companies.loc[0, "movie_id"] = 777777
    companies.to_parquet(path, index=False)

    _, violations = validate_curated(out_dir)

    assert any("movie_companies" in v for v in violations)


def write_manifest(path: Path, records: list[tuple[int, str, str]]) -> None:
    lines = [
        json.dumps(
            {
                "movie_id": movie_id,
                "endpoint": "movie",
                "fetched_at": fetched_at,
                "status": status,
                "error": None if status == "ok" else "boom",
            }
        )
        for movie_id, fetched_at, status in records
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_provenance_uses_latest_ok_manifest_record(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "movie"
    out_dir = tmp_path / "curated"
    full = load_fixture("movie_full.json")
    sibling = {**full, "id": 9100, "title": "Sequel"}
    minimal = load_fixture("movie_minimal.json")
    for m in (full, sibling, minimal):
        write_raw(raw_dir, "2026-11-28", m)
    write_manifest(
        tmp_path / "raw" / "_manifest.jsonl",
        [
            (full["id"], "2026-11-01T10:00:00+00:00", "ok"),
            (full["id"], "2026-11-20T10:00:00+00:00", "ok"),
            (full["id"], "2026-11-27T10:00:00+00:00", "failed"),
            (9100, "2026-11-05T10:00:00+00:00", "ok"),
            (minimal["id"], "2026-11-06T10:00:00+00:00", "failed"),
        ],
    )

    build_curated(raw_dir, out_dir)

    expected = {
        full["id"]: "2026-11-20T10:00:00+00:00",
        9100: "2026-11-05T10:00:00+00:00",
        minimal["id"]: "2026-11-28T00:00:00+00:00",  # only failed -> ingest date
    }
    for table in CURATED_TABLES:
        df = pd.read_parquet(out_dir / f"{table}.parquet")
        assert set(df["source"]) <= {"tmdb"}
        assert set(df["endpoint"]) <= {"movie"}
        if table == "collections":
            continue
        for movie_id, fetched_at in zip(df["movie_id"], df["fetched_at"], strict=True):
            assert fetched_at == expected[movie_id], table

    # Shared collection: the first movie (files are processed sorted) wins.
    collections = pd.read_parquet(out_dir / "collections.parquet")
    assert len(collections) == 1
    first_id = min(full["id"], 9100)
    assert collections.loc[0, "fetched_at"] == expected[first_id]


def test_provenance_falls_back_to_ingest_date_without_manifest(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw" / "movie"
    out_dir = tmp_path / "curated"
    write_raw(raw_dir, "2026-10-01", load_fixture("movie_full.json"))
    write_raw(raw_dir, "2026-11-02", load_fixture("movie_minimal.json"))

    counts = build_curated(raw_dir, out_dir)

    movies = pd.read_parquet(out_dir / "movies.parquet")
    assert sorted(movies["fetched_at"]) == [
        "2026-10-01T00:00:00+00:00",
        "2026-11-02T00:00:00+00:00",
    ]
    assert (movies["source"] == "tmdb").all()
    assert (movies["endpoint"] == "movie").all()
    validated_counts, violations = validate_curated(out_dir)
    assert validated_counts == counts
    assert violations == []
