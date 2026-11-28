from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from apps.ingest.catalog_ids import (
    ROW_COLUMNS,
    apply_filters,
    build_candidates,
    discover_year,
    top_popular,
    write_outputs,
)
from apps.ingest.client import TMDBError


def movie(
    movie_id: int,
    popularity: float = 5.0,
    adult: bool = False,
    video: bool = False,
) -> dict[str, Any]:
    return {
        "id": movie_id,
        "title": f"Movie {movie_id}",
        "release_date": "2000-01-01",
        "original_language": "en",
        "popularity": popularity,
        "vote_count": 100,
        "vote_average": 7.0,
        "adult": adult,
        "video": video,
        "genre_ids": [18],
    }


class FakeClient:
    """Canned discover pages keyed by (year, page); year None = popularity query."""

    def __init__(
        self,
        pages: dict[tuple[int | None, int], list[dict[str, Any]]],
        total_pages: dict[int | None, int] | None = None,
        fail: set[tuple[int | None, int]] | None = None,
    ) -> None:
        self.pages = pages
        self.total_pages = total_pages or {}
        self.fail = fail or set()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert params is not None
        self.calls.append((path, dict(params)))
        key = (params.get("primary_release_year"), params["page"])
        if key in self.fail:
            raise TMDBError(500, path)
        return {
            "page": params["page"],
            "results": self.pages.get(key, []),
            "total_pages": self.total_pages.get(key[0], 1),
            "total_results": 0,
        }

    def calls_for_year(self, year: int | None) -> int:
        return sum(1 for _, p in self.calls if p.get("primary_release_year") == year)


def test_page_cap_respects_pages_per_year() -> None:
    client = FakeClient(
        {(2000, p): [movie(p)] for p in range(1, 6)}, total_pages={2000: 5}
    )
    rows, fetched, failed = discover_year(client, 2000, 2, 20, "en-US")
    assert client.calls_for_year(2000) == 2
    assert fetched == 2
    assert failed == []
    assert [r["movie_id"] for r in rows] == [1, 2]
    assert all(r["release_year"] == 2000 for r in rows)


def test_page_cap_respects_total_pages() -> None:
    client = FakeClient({(2001, 1): [movie(1)]}, total_pages={2001: 1})
    _, fetched, _ = discover_year(client, 2001, 25, 20, "en-US")
    assert client.calls_for_year(2001) == 1
    assert fetched == 1


def test_params_sent() -> None:
    client = FakeClient({(1999, 1): [movie(1)]})
    discover_year(client, 1999, 1, 20, "fr-FR")
    path, params = client.calls[0]
    assert path == "/discover/movie"
    assert params["sort_by"] == "vote_count.desc"
    assert params["vote_count.gte"] == 20
    assert params["include_adult"] == "false"
    assert params["include_video"] == "false"
    assert params["primary_release_year"] == 1999
    assert params["language"] == "fr-FR"
    assert params["page"] == 1


def test_filters_log_counts_before_and_after(capsys: Any) -> None:
    rows = [
        movie(1) | {"release_year": 2000},
        movie(1) | {"release_year": 2001},  # duplicate across years
        movie(2, adult=True) | {"release_year": 2000},
        movie(3, video=True) | {"release_year": 2000},
        movie(4, popularity=0.5) | {"release_year": 2000},
        movie(5, popularity=3.0) | {"release_year": 2000},
    ]
    df = pd.DataFrame(rows).rename(columns={"id": "movie_id"})
    out, counts = apply_filters(df, pop_floor=1.0)
    assert sorted(out["movie_id"]) == [1, 5]
    assert [(c["before"], c["after"]) for c in counts] == [
        (6, 5),
        (5, 4),
        (4, 3),
        (3, 2),
    ]
    assert [c["step"] for c in counts] == [
        "dedupe_movie_id",
        "drop_adult",
        "drop_video",
        "drop_popularity_below_floor",
    ]
    printed = capsys.readouterr().out
    assert "drop_adult: 5 -> 4" in printed


def test_failed_page_recorded_and_other_years_processed() -> None:
    client = FakeClient(
        {(2000, 1): [movie(1)], (2000, 2): [movie(2)], (2001, 1): [movie(3)]},
        total_pages={2000: 3, 2001: 1},
        fail={(2000, 2)},
    )
    candidates, stats = build_candidates(client, 2000, 2001, 5, 20, 0.0, "en-US")
    assert stats["failed_pages"] == [[2000, 2]]
    assert sorted(candidates["movie_id"]) == [1, 3]
    assert stats["pages_requested"] == 3  # 2000: p1 ok + p2 failed; 2001: p1
    assert stats["total_requests"] == 3


def test_top_popular_ranks_are_ordered_and_deduped() -> None:
    client = FakeClient(
        {
            (None, 1): [movie(10), movie(11), movie(10)],
            (None, 2): [movie(11), movie(12)],
        },
        total_pages={None: 2},
    )
    df = top_popular(client, 5, "en-US")
    assert df["movie_id"].tolist() == [10, 11, 12]
    assert df["popularity_rank"].tolist() == [1, 2, 3]
    assert client.calls[0][1]["sort_by"] == "popularity.desc"
    assert client.calls[0][1]["include_adult"] == "false"
    assert len(client.calls) == 2


def test_outputs_written(tmp_path: Path) -> None:
    client = FakeClient(
        {(1995, 1): [movie(1), movie(2, adult=True)], (2005, 1): [movie(3)]},
    )
    candidates, stats = build_candidates(client, 1995, 2005, 1, 20, 0.0, "en-US")
    popular = top_popular(FakeClient({(None, 1): [movie(1), movie(3)]}), 1, "en-US")
    write_outputs(tmp_path, candidates, popular, stats)

    saved = pd.read_parquet(tmp_path / "candidate_ids.parquet")
    assert list(saved.columns) == [*ROW_COLUMNS, "source"]
    assert sorted(saved["movie_id"]) == [1, 3]
    assert (saved["source"] == "discover_year").all()

    ranks = pd.read_parquet(tmp_path / "top_popular_ids.parquet")
    assert list(ranks.columns) == ["movie_id", "popularity_rank"]

    saved_stats = json.loads((tmp_path / "candidate_ids_stats.json").read_text())
    assert saved_stats["source"] == "discover_year_fallback"
    assert saved_stats["export_blocked"] is True
    assert saved_stats["candidates_per_decade"] == {"1990": 1, "2000": 1}
    assert saved_stats["filters"][1] == {"step": "drop_adult", "before": 3, "after": 2}
