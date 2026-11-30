"""Catalog item index: aligned arrays used by every policy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

_NO_RELEASE = np.iinfo(np.int64).max  # films without a release date are never eligible


@dataclass(frozen=True)
class ItemIndex:
    """Aligned arrays over the catalog, all sorted by movie_id.

    movie_ids: sorted unique int64.
    popularity: float64 TMDB popularity.
    release_ts: int64 unix seconds of release_date at UTC midnight
        (int64 max when the date is missing).
    genres: bool matrix, n_items x n_genres.
    genre_ids: int64 genre id of each genres column.
    """

    movie_ids: np.ndarray
    popularity: np.ndarray
    release_ts: np.ndarray
    genres: np.ndarray
    genre_ids: np.ndarray

    def rows(self, ids: np.ndarray | list[int]) -> np.ndarray:
        """Row positions of ids; KeyError if any id is not in the index."""
        arr = np.asarray(ids, dtype=np.int64)
        if len(self.movie_ids) == 0:
            if arr.size:
                raise KeyError(f"unknown movie_ids: {arr[:5].tolist()}")
            return np.empty(0, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.movie_ids, arr), len(self.movie_ids) - 1)
        bad = self.movie_ids[pos] != arr
        if bad.any():
            raise KeyError(f"unknown movie_ids: {arr[bad][:5].tolist()}")
        return pos.astype(np.int64)

    @cached_property
    def popularity_pct(self) -> np.ndarray:
        """Percentile rank in [0, 1] within the index; ties averaged, top -> 1.0."""
        n = len(self.popularity)
        if n <= 1:
            return np.ones(n, dtype=np.float64)
        ranks = (
            pd.Series(self.popularity).rank(method="average").to_numpy(dtype=np.float64)
        )
        return (ranks - 1.0) / (n - 1.0)

    def eligible_at(self, ts: int) -> np.ndarray:
        """movie_ids released at or before ts (unix seconds), sorted."""
        return self.movie_ids[self.release_ts <= ts]

    @classmethod
    def from_frames(
        cls, catalog: pd.DataFrame, movies: pd.DataFrame, genres: pd.DataFrame
    ) -> ItemIndex:
        """Build from catalog (movie_id), movies (movie_id, popularity,
        release_date) and genres (movie_id, genre_id). Only catalog films are
        indexed; a catalog film missing from movies raises ValueError.
        """
        ids = np.sort(catalog["movie_id"].to_numpy(dtype=np.int64))
        if len(np.unique(ids)) != len(ids):
            raise ValueError("catalog has duplicate movie_ids")
        m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
        if m["popularity"].isna().any():
            raise ValueError(
                "catalog films missing from movies (or popularity is null)"
            )
        dates = pd.to_datetime(m["release_date"], errors="coerce", utc=True)
        epoch = pd.Timestamp(0, tz="UTC")
        secs = ((dates - epoch) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
        missing = np.isnan(secs)
        release_ts = np.where(missing, 0.0, secs).astype(np.int64)
        release_ts[missing] = _NO_RELEASE
        g = genres[genres["movie_id"].isin(ids)]
        genre_ids = np.sort(g["genre_id"].unique().astype(np.int64))
        matrix = np.zeros((len(ids), len(genre_ids)), dtype=bool)
        if len(g):
            r = np.searchsorted(ids, g["movie_id"].to_numpy(dtype=np.int64))
            c = np.searchsorted(genre_ids, g["genre_id"].to_numpy(dtype=np.int64))
            matrix[r, c] = True
        return cls(
            movie_ids=ids,
            popularity=m["popularity"].to_numpy(dtype=np.float64),
            release_ts=release_ts,
            genres=matrix,
            genre_ids=genre_ids,
        )

    @classmethod
    def from_paths(
        cls, catalog_path: Path | str, movies_path: Path | str, genres_path: Path | str
    ) -> ItemIndex:
        return cls.from_frames(
            pd.read_parquet(catalog_path, columns=["movie_id"]),
            pd.read_parquet(
                movies_path, columns=["movie_id", "popularity", "release_date"]
            ),
            pd.read_parquet(genres_path, columns=["movie_id", "genre_id"]),
        )
