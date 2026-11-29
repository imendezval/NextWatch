from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from apps.eval.movielens import (
    MovieLensData,
    coverage,
    load_movielens,
    main,
    map_to_catalog,
    render_coverage_report,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "M2.1" / "ml-fixture"
FILES = ("ratings.csv", "links.csv", "movies.csv")

# Catalog: 862 (movieId 1), 9087 (2), 949 (4 and 5), 500 (7), 1234 (never rated).
# TMDB 11 (movieId 6) is not in the catalog; movieId 3 has no tmdbId.
CATALOG_IDS = [862, 9087, 949, 500, 1234]


def build_zip(
    tmp_path: Path, folder: str = "ml-latest-small", name: str | None = None
) -> Path:
    """Zip the fixture CSVs under `<folder>/`, like a real MovieLens download."""
    zip_path = tmp_path / (name or f"{folder}.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file in FILES:
            zf.write(FIXTURE_DIR / file, f"{folder}/{file}")
        zf.writestr(f"{folder}/tags.csv", "userId,movieId,tag,timestamp\n1,1,pixar,5\n")
    return zip_path


@pytest.fixture
def data(tmp_path: Path) -> MovieLensData:
    return load_movielens(build_zip(tmp_path))


def test_load_dtypes(data: MovieLensData) -> None:
    assert list(data.ratings.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert str(data.ratings["userId"].dtype) == "int32"
    assert str(data.ratings["movieId"].dtype) == "int32"
    assert str(data.ratings["rating"].dtype) == "float32"
    assert str(data.ratings["timestamp"].dtype) == "int64"
    assert str(data.links["tmdbId"].dtype) == "Int64"
    assert str(data.links["imdbId"].dtype) == "string"
    assert len(data.ratings) == 15


def test_load_keeps_leading_zeros_and_empty_tmdb(data: MovieLensData) -> None:
    links = data.links.set_index("movieId")
    assert links.loc[1, "imdbId"] == "0114709"
    assert links.loc[7, "imdbId"] == "0000007"
    assert bool(links["tmdbId"].isna().loc[3])
    assert int(links["tmdbId"].notna().sum()) == 6


def test_load_quoted_title_and_no_genres(data: MovieLensData) -> None:
    movies = data.movies.set_index("movieId")
    assert movies.loc[2, "title"] == "American President, The (1995)"
    assert movies.loc[7, "genres"] == "(no genres listed)"
    assert len(data.movies) == 7


def test_load_32m_folder_name(tmp_path: Path) -> None:
    loaded = load_movielens(build_zip(tmp_path, folder="ml-32m"))
    assert len(loaded.ratings) == 15


def test_load_ignores_folder_name(tmp_path: Path) -> None:
    loaded = load_movielens(build_zip(tmp_path, folder="whatever/nested", name="x.zip"))
    assert len(loaded.links) == 7


def test_map_drops_unmapped_and_not_in_catalog(data: MovieLensData) -> None:
    out = map_to_catalog(data, CATALOG_IDS)
    assert set(out["movie_id"]) == {862, 9087, 949, 500}
    # movieId 3 (no tmdbId) and movieId 6 (tmdb 11, not in catalog) are gone.
    assert 11 not in set(out["movie_id"])
    assert len(out) == 9


def test_map_dtypes_and_order(data: MovieLensData) -> None:
    out = map_to_catalog(data, CATALOG_IDS)
    assert list(out.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert [str(t) for t in out.dtypes] == ["int64", "int64", "float32", "int64"]
    expected = [
        (1, 862, 100),
        (1, 9087, 200),
        (1, 949, 500),
        (2, 862, 150),
        (2, 949, 250),
        (2, 500, 350),
        (3, 862, 120),
        (4, 9087, 90),
        (4, 949, 100),
    ]
    assert (
        list(zip(out["user_id"], out["movie_id"], out["timestamp"], strict=True))
        == expected
    )


def test_map_duplicate_tmdb_keeps_latest_then_highest_rating(
    data: MovieLensData,
) -> None:
    out = map_to_catalog(data, CATALOG_IDS).set_index(["user_id", "movie_id"])
    # user 1 rated movieId 4 (3.5 at 400) and movieId 5 (4.5 at 500): latest wins.
    assert out.loc[(1, 949), "rating"] == pytest.approx(4.5)
    assert out.loc[(1, 949), "timestamp"] == 500
    # user 4 rated both at timestamp 100 (4.5 and 3.0): tie goes to higher rating.
    assert out.loc[(4, 949), "rating"] == pytest.approx(4.5)
    assert out.index.is_unique


def test_map_empty_catalog(data: MovieLensData) -> None:
    out = map_to_catalog(data, [])
    assert out.empty
    assert list(out.columns) == ["user_id", "movie_id", "rating", "timestamp"]


def test_coverage_matches_hand_computed(data: MovieLensData) -> None:
    interactions = map_to_catalog(data, CATALOG_IDS)
    stats = coverage(data, CATALOG_IDS, interactions, min_ratings=3)
    assert stats["n_ml_movies"] == 7
    assert stats["n_with_tmdb_id"] == 6
    assert stats["n_in_catalog"] == 5
    assert stats["share_movies_with_tmdb"] == pytest.approx(6 / 7)
    assert stats["share_movies_in_catalog"] == pytest.approx(5 / 7)
    assert stats["n_ratings"] == 15
    assert stats["n_ratings_in_catalog"] == 11
    assert stats["share_ratings_in_catalog"] == pytest.approx(11 / 15)
    assert stats["n_interactions"] == 9
    assert stats["n_users"] == 4
    assert stats["n_users_with_min_ratings"] == 2
    assert stats["n_catalog"] == 5
    assert stats["share_catalog_rated"] == pytest.approx(4 / 5)
    assert stats["duplicate_tmdb_ids"] == 1
    json.dumps(stats)  # must be JSON serialisable


def test_coverage_empty_interactions(data: MovieLensData) -> None:
    interactions = map_to_catalog(data, [])
    stats = coverage(data, [], interactions, min_ratings=1)
    assert stats["n_in_catalog"] == 0
    assert stats["share_catalog_rated"] == 0.0
    assert stats["n_users_with_min_ratings"] == 0


def test_report_header_and_numbers(data: MovieLensData) -> None:
    interactions = map_to_catalog(data, CATALOG_IDS)
    stats = coverage(data, CATALOG_IDS, interactions, min_ratings=3)
    report = render_coverage_report(stats, "ml-latest-small")
    assert (
        "Derived from MovieLens ml-latest-small (research use only; not redistributable)"
        in report
    )
    assert "73.3%" in report  # 11 / 15 ratings


def _write_catalog(path: Path) -> None:
    pd.DataFrame({"movie_id": CATALOG_IDS, "catalog_version": "v1"}).to_parquet(
        path, index=False
    )


def test_cli_end_to_end(tmp_path: Path) -> None:
    zip_path = build_zip(tmp_path)
    catalog = tmp_path / "catalog.parquet"
    _write_catalog(catalog)
    out = tmp_path / "eval" / "interactions.parquet"
    stats_path = tmp_path / "eval" / "movielens_coverage.json"
    report = tmp_path / "docs" / "reports" / "movielens_coverage.md"

    code = main(
        [
            "--zip",
            str(zip_path),
            "--catalog",
            str(catalog),
            "--variant",
            "ml-latest-small",
            "--min-ratings",
            "3",
            "--out",
            str(out),
            "--stats",
            str(stats_path),
            "--report",
            str(report),
        ]
    )
    assert code == 0
    interactions = pd.read_parquet(out)
    assert len(interactions) == 9
    assert str(interactions["movie_id"].dtype) == "int64"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["n_users_with_min_ratings"] == 2
    assert stats["variant"] == "ml-latest-small"
    assert "research use only" in report.read_text(encoding="utf-8")


def test_cli_missing_zip_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "data" / "external" / "movielens" / "ml-latest-small.zip"
    code = main(["--zip", str(missing), "--out", str(tmp_path / "o.parquet")])
    assert code == 2
    assert str(missing) in capsys.readouterr().err
    assert not (tmp_path / "o.parquet").exists()
