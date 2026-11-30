"""MovieLens loader and catalog mapping (milestone M2.1).

MovieLens is used for research and offline evaluation only. Its files are never
committed and never redistributed; every artefact derived from it says so.
Ratings are mapped to TMDB ids through `links.csv`, then restricted to the
catalog. Files are read straight from the downloaded zip.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CATALOG = Path("data/curated/catalog.parquet")
DEFAULT_OUT = Path("data/eval/interactions.parquet")
DEFAULT_STATS = Path("data/eval/movielens_coverage.json")
DEFAULT_REPORT = Path("docs/reports/movielens_coverage.md")
DEFAULT_VARIANT = "ml-latest-small"
DEFAULT_MIN_RATINGS = 20

EXIT_MISSING_ZIP = 2

RATINGS_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}
LINKS_DTYPES = {"movieId": "int32", "imdbId": "string", "tmdbId": "Int64"}
MOVIES_DTYPES = {"movieId": "int32", "title": "string", "genres": "string"}

INTERACTION_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
RATINGS_CHUNK_ROWS = 4_000_000

LICENCE_NOTE = "research use only; not redistributable"


@dataclass(frozen=True)
class MovieLensData:
    ratings: pd.DataFrame
    links: pd.DataFrame
    movies: pd.DataFrame


def _find_member(zf: zipfile.ZipFile, basename: str) -> str:
    suffix = "/" + basename
    for name in zf.namelist():
        if name == basename or name.endswith(suffix):
            return name
    raise FileNotFoundError(f"{basename} not found in zip {zf.filename}")


def _read_csv(
    zf: zipfile.ZipFile, basename: str, dtypes: dict[str, str]
) -> pd.DataFrame:
    member = _find_member(zf, basename)
    with zf.open(member) as handle:
        # `dtype` keys double as `usecols`, so unused columns are never parsed.
        # Chunked reads keep peak memory flat for the 32M-row ratings file.
        chunks = pd.read_csv(
            handle,
            usecols=list(dtypes),
            dtype=dtypes,  # type: ignore[arg-type]
            chunksize=RATINGS_CHUNK_ROWS,
        )
        frames = list(chunks)
    if not frames:
        return pd.DataFrame({col: pd.Series(dtype=dt) for col, dt in dtypes.items()})
    frame = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    return frame[list(dtypes)]


def load_movielens(zip_path: str | Path) -> MovieLensData:
    """Read ratings, links and movies from a MovieLens zip (tags are skipped)."""
    with zipfile.ZipFile(zip_path) as zf:
        ratings = _read_csv(zf, "ratings.csv", RATINGS_DTYPES)
        links = _read_csv(zf, "links.csv", LINKS_DTYPES)
        movies = _read_csv(zf, "movies.csv", MOVIES_DTYPES)
    return MovieLensData(ratings=ratings, links=links, movies=movies)


def _catalog_series(catalog_ids: Iterable[int]) -> pd.Series:
    return pd.Series(list(catalog_ids), dtype="int64").drop_duplicates()


def _movie_to_tmdb(links: pd.DataFrame) -> pd.DataFrame:
    """MovieLens movieId -> tmdbId for rows that have a tmdbId."""
    mapped = links.loc[links["tmdbId"].notna(), ["movieId", "tmdbId"]]
    return pd.DataFrame(
        {
            "movieId": mapped["movieId"].astype("int64").to_numpy(),
            "movie_id": mapped["tmdbId"].astype("int64").to_numpy(),
        }
    )


def map_to_catalog(data: MovieLensData, catalog_ids: Iterable[int]) -> pd.DataFrame:
    """Interactions on catalog films, keyed by TMDB id.

    Ratings whose movieId has no tmdbId, or a tmdbId outside the catalog, are
    dropped. If several movieIds map to one tmdbId, each (user, film) keeps the
    latest rating (ties: the higher rating).
    """
    mapping = _movie_to_tmdb(data.links)
    mapping = mapping[mapping["movie_id"].isin(_catalog_series(catalog_ids))]
    ratings = data.ratings.rename(columns={"userId": "user_id"})
    ratings = ratings.assign(movieId=ratings["movieId"].astype("int64"))
    merged = ratings.merge(mapping, on="movieId", how="inner")
    out = pd.DataFrame(
        {
            "user_id": merged["user_id"].astype("int64"),
            "movie_id": merged["movie_id"].astype("int64"),
            "rating": merged["rating"].astype("float32"),
            "timestamp": merged["timestamp"].astype("int64"),
        }
    )
    out = out.sort_values(["user_id", "movie_id", "timestamp", "rating"], kind="stable")
    out = out.drop_duplicates(["user_id", "movie_id"], keep="last")
    out = out.sort_values(["user_id", "timestamp", "movie_id"], kind="stable")
    return out.reset_index(drop=True)[INTERACTION_COLUMNS]


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def coverage(
    data: MovieLensData,
    catalog_ids: Iterable[int],
    interactions: pd.DataFrame,
    min_ratings: int,
) -> dict[str, Any]:
    """Coverage of MovieLens by the catalog.

    `n_ratings_in_catalog` counts raw ratings whose movieId maps into the
    catalog; `n_interactions` is the count after duplicate-tmdbId resolution.
    """
    catalog = _catalog_series(catalog_ids)
    mapping = _movie_to_tmdb(data.links).drop_duplicates("movieId")
    in_catalog_map = mapping[mapping["movie_id"].isin(catalog)]

    ml_movie_ids = data.movies["movieId"].astype("int64").drop_duplicates()
    n_ml_movies = len(ml_movie_ids)
    n_with_tmdb = int(ml_movie_ids.isin(mapping["movieId"]).sum())
    n_in_catalog = int(ml_movie_ids.isin(in_catalog_map["movieId"]).sum())

    n_ratings = len(data.ratings)
    n_ratings_in_catalog = int(
        data.ratings["movieId"].isin(in_catalog_map["movieId"]).sum()
    )

    per_user = interactions.groupby("user_id").size()
    return {
        "n_ml_movies": n_ml_movies,
        "n_with_tmdb_id": n_with_tmdb,
        "n_in_catalog": n_in_catalog,
        "share_movies_with_tmdb": _share(n_with_tmdb, n_ml_movies),
        "share_movies_in_catalog": _share(n_in_catalog, n_ml_movies),
        "n_ratings": n_ratings,
        "n_ratings_in_catalog": n_ratings_in_catalog,
        "share_ratings_in_catalog": _share(n_ratings_in_catalog, n_ratings),
        "n_interactions": len(interactions),
        "n_users": int(data.ratings["userId"].nunique()),
        "min_ratings": int(min_ratings),
        "n_users_with_min_ratings": int((per_user >= min_ratings).sum()),
        "n_catalog": len(catalog),
        "share_catalog_rated": _share(
            int(catalog.isin(interactions["movie_id"]).sum()), len(catalog)
        ),
        "duplicate_tmdb_ids": int((mapping["movie_id"].value_counts() > 1).sum()),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_coverage_report(stats: dict[str, Any], variant: str) -> str:
    rows = [
        ("MovieLens films", f"{stats['n_ml_movies']:,}"),
        (
            "Films with a TMDB id (links.csv)",
            f"{stats['n_with_tmdb_id']:,} ({_pct(stats['share_movies_with_tmdb'])})",
        ),
        (
            "Films in the catalog",
            f"{stats['n_in_catalog']:,} ({_pct(stats['share_movies_in_catalog'])})",
        ),
        ("Ratings", f"{stats['n_ratings']:,}"),
        (
            "Ratings on catalog films",
            f"{stats['n_ratings_in_catalog']:,} ({_pct(stats['share_ratings_in_catalog'])})",
        ),
        ("Interactions after duplicate resolution", f"{stats['n_interactions']:,}"),
        ("Users", f"{stats['n_users']:,}"),
        (
            f"Users with at least {stats['min_ratings']} catalog ratings",
            f"{stats['n_users_with_min_ratings']:,}",
        ),
        ("Catalog films", f"{stats['n_catalog']:,}"),
        ("Catalog films with at least one rating", _pct(stats["share_catalog_rated"])),
        (
            "TMDB ids hit by more than one MovieLens film",
            f"{stats['duplicate_tmdb_ids']:,}",
        ),
    ]
    lines = [
        "# MovieLens coverage",
        "",
        f"Derived from MovieLens {variant} ({LICENCE_NOTE}).",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        *[f"| {name} | {value} |" for name, value in rows],
        "",
        "Films are mapped through `links.csv` (`tmdbId`) to the catalog. Where several "
        "MovieLens films share one TMDB id, each user keeps the latest rating for it.",
        "",
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="zip_path", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--min-ratings", type=int, default=DEFAULT_MIN_RATINGS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.zip_path.is_file():
        print(
            f"error: MovieLens zip not found at {args.zip_path}. Download "
            f"{args.variant}.zip from https://grouplens.org/datasets/movielens/ "
            "and place it there.",
            file=sys.stderr,
        )
        return EXIT_MISSING_ZIP
    if not args.catalog.is_file():
        print(f"error: catalog not found at {args.catalog}", file=sys.stderr)
        return EXIT_MISSING_ZIP

    catalog_ids = pd.read_parquet(args.catalog, columns=["movie_id"])["movie_id"]
    logger.info("catalog: %d films", len(catalog_ids))

    data = load_movielens(args.zip_path)
    logger.info(
        "loaded %s: %d ratings, %d links, %d movies",
        args.variant,
        len(data.ratings),
        len(data.links),
        len(data.movies),
    )

    interactions = map_to_catalog(data, catalog_ids)
    stats = coverage(data, catalog_ids, interactions, args.min_ratings)
    stats["variant"] = args.variant
    logger.info(
        "mapped %d interactions; %.1f%% of ratings, %.1f%% of films in catalog",
        len(interactions),
        stats["share_ratings_in_catalog"] * 100,
        stats["share_movies_in_catalog"] * 100,
    )

    for path in (args.out, args.stats, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    interactions.to_parquet(args.out, index=False)
    args.stats.write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.report.write_text(
        render_coverage_report(stats, args.variant), encoding="utf-8"
    )
    logger.info("wrote %s, %s, %s", args.out, args.stats, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
