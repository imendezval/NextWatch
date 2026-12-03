"""ItemMeta: side index aligned with `ItemIndex` rows.

Holds the per-film facts the deck sources need beyond the content vectors:
which TMDB collection a film belongs to, who directed / top-billed it, and
its decade. `ItemIndex` itself is not widened.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.recsys.items import ItemIndex

_NO_RELEASE = np.iinfo(np.int64).max
_TOP_CAST = 3  # cast_order < 3 counts as a top-billed actor


@dataclass(frozen=True)
class ItemMeta:
    """Per-row metadata, row-aligned with an `ItemIndex`.

    collection: int64 collection_id per row, -1 when the film has none.
    people: (n_items, n_people) float32 0/1 csr; directors (crew job ==
        "Director") plus top-3 billed cast (cast_order < 3). Columns are the
        distinct person_ids seen on indexed films, sorted.
    decade: int64 decade per row (e.g. 1990), -1 when the release date is
        unknown.
    """

    collection: np.ndarray
    people: sp.csr_matrix
    decade: np.ndarray

    @classmethod
    def from_frames(
        cls,
        items: ItemIndex,
        collections: pd.DataFrame,
        crew: pd.DataFrame,
        cast: pd.DataFrame,
    ) -> ItemMeta:
        """Build from collections (movie_id, collection_id), crew (movie_id,
        person_id, job) and cast (movie_id, person_id, cast_order). Rows for
        films outside the index are ignored. A film with several collection
        rows keeps the smallest collection_id.
        """
        ids = items.movie_ids
        n = len(ids)

        collection = np.full(n, -1, dtype=np.int64)
        c = collections[["movie_id", "collection_id"]].dropna()
        c = c[c["movie_id"].isin(ids)]
        if len(c):
            c = c.sort_values(["movie_id", "collection_id"], kind="stable")
            c = c.drop_duplicates("movie_id")
            rows = np.searchsorted(ids, c["movie_id"].to_numpy(np.int64))
            collection[rows] = c["collection_id"].to_numpy(np.int64)

        directors = crew.loc[crew["job"] == "Director", ["movie_id", "person_id"]]
        cast_order = pd.to_numeric(cast["cast_order"], errors="coerce")
        top_cast = cast.loc[cast_order < _TOP_CAST, ["movie_id", "person_id"]]
        pairs = pd.concat([directors, top_cast], ignore_index=True)
        pairs = pairs[pairs["movie_id"].isin(ids)].drop_duplicates()
        if len(pairs):
            people_ids, cols = np.unique(
                pairs["person_id"].to_numpy(np.int64), return_inverse=True
            )
            rows = np.searchsorted(ids, pairs["movie_id"].to_numpy(np.int64))
            people = sp.csr_matrix(
                (np.ones(len(pairs), dtype=np.float32), (rows, cols)),
                shape=(n, len(people_ids)),
            )
        else:
            people = sp.csr_matrix((n, 0), dtype=np.float32)

        decade = np.full(n, -1, dtype=np.int64)
        known = items.release_ts != _NO_RELEASE
        if known.any():
            years = (
                items.release_ts[known]
                .astype("datetime64[s]")
                .astype("datetime64[Y]")
                .astype(np.int64)
                + 1970
            )
            decade[known] = years // 10 * 10
        return cls(collection=collection, people=people, decade=decade)

    @classmethod
    def from_paths(cls, items: ItemIndex, curated_dir: Path | str) -> ItemMeta:
        """Read movie_collection / movie_crew / movie_cast parquet files from
        curated_dir (only the needed columns)."""
        d = Path(curated_dir)
        return cls.from_frames(
            items,
            pd.read_parquet(
                d / "movie_collection.parquet", columns=["movie_id", "collection_id"]
            ),
            pd.read_parquet(
                d / "movie_crew.parquet", columns=["movie_id", "person_id", "job"]
            ),
            pd.read_parquet(
                d / "movie_cast.parquet",
                columns=["movie_id", "person_id", "cast_order"],
            ),
        )
