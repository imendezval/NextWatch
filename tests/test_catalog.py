from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.ingest.catalog import (
    CATALOG_COLUMNS,
    CatalogParams,
    apply_eligibility,
    assign_lang_groups,
    build_catalog,
    compute_quotas,
    main,
    render_report,
    stratify,
    top_popular_overlap,
)


def make_movie(movie_id: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "movie_id": movie_id,
        "title": f"Movie {movie_id}",
        "overview": "A film.",
        "release_date": "1995-06-01",
        "runtime": 100,
        "popularity": 5.0,
        "vote_average": 7.0,
        "vote_count": 100,
        "original_language": "en",
        "status": "Released",
        "poster_path": "/p.jpg",
    }
    row.update(overrides)
    return row


def frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


PARAMS = CatalogParams(min_runtime=40, min_year=1920, min_votes=20)


def test_each_filter_removes_exactly_intended_rows() -> None:
    rows = [
        make_movie(1),
        make_movie(2, status="Rumored"),
        make_movie(3, runtime=39),
        make_movie(4, runtime=None),
        make_movie(5, overview="   "),
        make_movie(6, overview=None),
        make_movie(7, release_date=None),
        make_movie(8, release_date="not-a-date"),
        make_movie(9, release_date="1919-12-31"),
        make_movie(10, poster_path=None),
        make_movie(11, poster_path=""),
        make_movie(12, vote_count=19),
        make_movie(13, runtime=40, vote_count=20, release_date="1920-01-01"),
    ]
    eligible, funnel = apply_eligibility(frame(rows), PARAMS)
    assert sorted(eligible["movie_id"]) == [1, 13]
    by_step = {f["step"]: f for f in funnel}
    assert [f["after"] for f in funnel] == [13, 12, 10, 8, 6, 5, 3, 2]
    assert by_step["status == Released"]["before"] == 13
    assert by_step["runtime >= 40"]["after"] == 10
    assert by_step["overview present"]["after"] == 8
    assert by_step["release date present and valid"]["after"] == 6
    assert by_step["release year >= 1920"]["after"] == 5
    assert by_step["poster present"]["after"] == 3
    assert by_step["vote_count >= 20"]["after"] == 2
    for prev, cur in zip(funnel, funnel[1:], strict=False):
        assert cur["before"] == prev["after"]


def test_eligibility_adds_year_and_decade() -> None:
    eligible, _ = apply_eligibility(
        frame([make_movie(1, release_date="1999-12-31")]), PARAMS
    )
    assert eligible.loc[0, "release_year"] == 1999
    assert eligible.loc[0, "decade"] == 1990


def test_lang_groups_top_n_kept_rest_other() -> None:
    langs = ["en"] * 5 + ["fr"] * 3 + ["ja"] * 2 + ["de", "it"]
    df = frame([make_movie(i, original_language=lang) for i, lang in enumerate(langs)])
    df["decade"] = 1990
    out = assign_lang_groups(df, 2)
    assert set(out["lang_group"]) == {"en", "fr", "other"}
    assert (out.loc[out["original_language"] == "ja", "lang_group"] == "other").all()
    assert (out.loc[out["original_language"] == "en", "lang_group"] == "en").all()


def bucket_frame(sizes: dict[tuple[int, str], int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    mid = 0
    for (decade, lang), n in sizes.items():
        for i in range(n):
            mid += 1
            rows.append(
                make_movie(mid, vote_count=1000 - i, popularity=float(i))
                | {"decade": decade, "lang_group": lang, "original_language": lang}
            )
    return frame(rows)


SIZES = {
    (2010, "en"): 800,
    (2010, "fr"): 100,
    (1950, "en"): 60,
    (1950, "ja"): 10,
    (1930, "other"): 5,
}


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("target", [1, 50, 333, 700, 974])
def test_stratify_total_exact_and_within_bucket_size(alpha: float, target: int) -> None:
    selected, buckets = stratify(bucket_frame(SIZES), target, alpha)
    assert len(selected) == target
    assert sum(b["quota"] for b in buckets) == target
    assert all(b["quota"] <= b["n_eligible"] for b in buckets)
    counts = selected.groupby(["decade", "lang_group"]).size()
    for b in buckets:
        assert int(counts.get((b["decade"], b["lang_group"]), 0)) == b["quota"]


def test_alpha_one_is_proportional() -> None:
    _, buckets = stratify(bucket_frame(SIZES), 487, 1.0)  # half of 975
    for b in buckets:
        assert abs(b["quota"] - b["n_eligible"] * 487 / 975) <= 1


def test_alpha_zero_equal_caps_with_small_buckets_fully_taken() -> None:
    _, buckets = stratify(bucket_frame(SIZES), 200, 0.0)
    q = {(b["decade"], b["lang_group"]): b["quota"] for b in buckets}
    # small buckets (5, 10) fully taken, remainder shared equally among the other three
    assert q[(1930, "other")] == 5
    assert q[(1950, "ja")] == 10
    assert q[(1950, "en")] == 60  # below the common cap of ~62.5, fully taken
    big = [q[(2010, "en")], q[(2010, "fr")]]
    assert sum(big) == 125
    assert max(big) - min(big) <= 1


def test_alpha_reduces_dominance() -> None:
    _, flat = stratify(bucket_frame(SIZES), 300, 1.0)
    _, damped = stratify(bucket_frame(SIZES), 300, 0.5)

    def big(buckets: list[dict[str, Any]]) -> int:
        return next(
            b["quota"]
            for b in buckets
            if (b["decade"], b["lang_group"]) == (2010, "en")
        )

    assert big(damped) < big(flat)


def test_eligible_at_most_target_takes_all() -> None:
    df = bucket_frame(SIZES)
    selected, buckets = stratify(df, 5000, 0.5)
    assert len(selected) == len(df)
    assert all(b["quota"] == b["n_eligible"] for b in buckets)
    assert compute_quotas({(1990, "en"): 3}, 3, 0.5) == {(1990, "en"): 3}


def test_deterministic_and_ordered_by_vote_count() -> None:
    df = bucket_frame({(2000, "en"): 50, (2000, "fr"): 50})
    a, _ = stratify(df, 40, 0.5)
    b, _ = stratify(df.sample(frac=1.0, random_state=3), 40, 0.5)
    pd.testing.assert_frame_equal(a, b)
    # the best-voted films of each bucket are the ones kept
    for lang, g in a.groupby("lang_group"):
        assert sorted(g["bucket_rank"]) == list(range(1, len(g) + 1))
        dropped = df[(df["lang_group"] == lang) & ~df["movie_id"].isin(a["movie_id"])]
        assert len(dropped) + len(g) == 50
        assert g["vote_count"].min() > dropped["vote_count"].max()


def test_within_bucket_tiebreaks() -> None:
    rows = [
        make_movie(3, vote_count=10, popularity=1.0),
        make_movie(1, vote_count=10, popularity=1.0),
        make_movie(2, vote_count=10, popularity=9.0),
        make_movie(4, vote_count=50, popularity=0.0),
    ]
    df = frame(rows)
    df["decade"] = 1990
    df["lang_group"] = "en"
    selected, _ = stratify(df, 3, 0.5)
    assert sorted(selected["movie_id"]) == [1, 2, 4]  # 3 loses the id tie-break to 1
    ranks = dict(zip(selected["movie_id"], selected["bucket_rank"], strict=True))
    assert ranks == {4: 1, 2: 2, 1: 3}


def test_top_popular_share_toy() -> None:
    res = top_popular_overlap([1, 2, 3, 4], [3, 4, 5, 6, 7, 8, 9, 10])
    assert res["n_in_top_popular"] == 2
    assert res["share_in_top_popular"] == 0.5
    assert res["top_popular_covered"] == 0.25
    assert top_popular_overlap([], [1])["share_in_top_popular"] == 0.0


def small_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for i in range(1, 41):
        rows.append(
            make_movie(
                i,
                original_language="en" if i <= 25 else ("fr" if i <= 35 else "ko"),
                release_date=f"{1950 if i % 2 else 2005}-03-04",
                vote_count=20 + i,
            )
        )
    rows.append(make_movie(100, status="Planned"))
    movies = frame(rows)
    genres = pd.DataFrame(
        {
            "movie_id": [1, 1, 2, 3, 100],
            "genre_id": [18, 35, 18, 35, 18],
            "genre_name": ["Drama", "Comedy", "Drama", "Comedy", "Drama"],
        }
    )
    top = pd.DataFrame({"movie_id": [1, 2, 999], "popularity_rank": [1, 2, 3]})
    return movies, genres, top


def test_report_sections_and_final_size() -> None:
    movies, genres, top = small_inputs()
    params = CatalogParams(target_size=40, lang_groups_top_n=2, min_votes=20)
    catalog, stats, report = build_catalog(
        movies, genres, top, params, date(2026, 1, 2)
    )
    assert len(catalog) == 40 == stats["final_size"]
    assert stats["n_eligible"] == 40
    for section in [
        "# Catalog v1",
        "2026-01-02",
        "/discover/movie",
        "## Final size",
        "**40**",
        "## Eligibility funnel",
        "## Distribution by decade",
        "## Distribution by language group",
        "Top 15 original languages",
        "## Distribution by genre",
        "## Popularity overlap",
        "## Decade x language group",
        "## Stratification parameters",
        "stratify_alpha",
    ]:
        assert section in report
    assert "Drama" in report and "Comedy" in report
    assert "%" in report
    # top-popular numbers: share and coverage are formatted with 1 decimal
    share = stats["n_in_top_popular"] / 40
    assert f"{share * 100:.1f}%" in report


def test_render_report_top_popular_percentages() -> None:
    selected = frame(
        [make_movie(i) | {"decade": 1990, "lang_group": "en"} for i in range(1, 5)]
    )
    overlap = top_popular_overlap([1, 2, 3, 4], [3, 4, 5, 6, 7, 8, 9, 10])
    genres = pd.DataFrame({"movie_id": [1], "genre_id": [1], "genre_name": ["Drama"]})
    report = render_report(
        selected, genres, overlap, [], CatalogParams(), 4, date(2026, 1, 1)
    )
    assert "2 (50.0% of the catalog)" in report
    assert "25.0%" in report


def test_end_to_end(tmp_path: Path) -> None:
    movies, genres, top = small_inputs()
    mp, gp, tp = (
        tmp_path / "movies.parquet",
        tmp_path / "genres.parquet",
        tmp_path / "top.parquet",
    )
    movies.to_parquet(mp)
    genres.to_parquet(gp)
    top.to_parquet(tp)
    out, stats, rep = (
        tmp_path / "o" / "catalog.parquet",
        tmp_path / "s.json",
        tmp_path / "r.md",
    )
    rc = main(
        [
            "--movies", str(mp), "--genres", str(gp), "--top-popular", str(tp),
            "--out", str(out), "--stats", str(stats), "--report", str(rep),
            "--version", "v9", "--target-size", "30", "--lang-groups-top-n", "2",
        ]
    )  # fmt: skip
    assert rc == 0
    cat = pd.read_parquet(out)
    assert list(cat.columns) == CATALOG_COLUMNS
    assert len(cat) == 30
    assert (cat["catalog_version"] == "v9").all()
    assert cat["movie_id"].is_monotonic_increasing
    assert set(cat["lang_group"]) <= {"en", "fr", "other"}
    assert "Catalog v9" in rep.read_text()
    assert stats.exists()
