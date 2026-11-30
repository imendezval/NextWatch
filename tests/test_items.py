from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from apps.recsys.items import ItemIndex


def _ts(date: str) -> int:
    return int(datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp())


def _index() -> ItemIndex:
    catalog = pd.DataFrame({"movie_id": [30, 10, 20, 40]})
    movies = pd.DataFrame(
        {
            "movie_id": [10, 20, 30, 40, 50],
            "popularity": [5.0, 5.0, 9.0, 1.0, 100.0],
            "release_date": [
                "1999-12-31",
                "2000-01-01",
                "2001-06-15",
                "",
                "2002-01-01",
            ],
        }
    )
    genres = pd.DataFrame(
        {
            "movie_id": [10, 10, 20, 30, 50],
            "genre_id": [28, 12, 12, 35, 99],
        }
    )
    return ItemIndex.from_frames(catalog, movies, genres)


def test_from_frames_only_catalog_sorted() -> None:
    idx = _index()
    assert idx.movie_ids.tolist() == [10, 20, 30, 40]
    assert idx.movie_ids.dtype == np.int64
    assert idx.popularity.tolist() == [5.0, 5.0, 9.0, 1.0]
    assert idx.release_ts[0] == _ts("1999-12-31")
    assert idx.release_ts[1] == _ts("2000-01-01")
    # genre 99 belongs only to a non-catalog film, so it is not a column
    assert idx.genre_ids.tolist() == [12, 28, 35]
    assert idx.genres.dtype == bool
    assert idx.genres.tolist() == [
        [True, True, False],
        [True, False, False],
        [False, False, True],
        [False, False, False],
    ]


def test_missing_catalog_film_in_movies_raises() -> None:
    with pytest.raises(ValueError):
        ItemIndex.from_frames(
            pd.DataFrame({"movie_id": [1, 2]}),
            pd.DataFrame(
                {"movie_id": [1], "popularity": [1.0], "release_date": ["2000-01-01"]}
            ),
            pd.DataFrame({"movie_id": [1], "genre_id": [1]}),
        )


def test_rows_and_keyerror() -> None:
    idx = _index()
    assert idx.rows([30, 10]).tolist() == [2, 0]
    assert idx.rows(np.array([], dtype=np.int64)).tolist() == []
    with pytest.raises(KeyError):
        idx.rows([10, 11])
    with pytest.raises(KeyError):
        idx.rows([999])  # beyond the last id
    with pytest.raises(KeyError):
        idx.rows([1])  # before the first id


def test_popularity_pct_ties_and_range() -> None:
    pct = _index().popularity_pct
    # popularity [5, 5, 9, 1] -> ranks [2.5, 2.5, 4, 1] -> (rank - 1) / 3
    assert pct.tolist() == pytest.approx([0.5, 0.5, 1.0, 0.0])
    assert pct.min() >= 0.0
    assert pct.max() == 1.0


def test_popularity_pct_single_item() -> None:
    idx = ItemIndex.from_frames(
        pd.DataFrame({"movie_id": [1]}),
        pd.DataFrame(
            {"movie_id": [1], "popularity": [3.0], "release_date": ["2000-01-01"]}
        ),
        pd.DataFrame({"movie_id": [1], "genre_id": [1]}),
    )
    assert idx.popularity_pct.tolist() == [1.0]


def test_eligible_at() -> None:
    idx = _index()
    assert idx.eligible_at(_ts("1999-12-31")).tolist() == [10]
    assert idx.eligible_at(_ts("2000-01-01")).tolist() == [10, 20]  # inclusive
    assert idx.eligible_at(_ts("1990-01-01")).tolist() == []
    # film 40 has no release date, so it is never eligible
    assert idx.eligible_at(_ts("2100-01-01")).tolist() == [10, 20, 30]
