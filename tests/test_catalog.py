from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from apps.ingest.catalog import (
    CATALOG_COLUMNS,
    NOT_IN_CURATED,
    CatalogParams,
    apply_eligibility,
    assign_lang_groups,
    build_catalog,
    compute_quotas,
    main,
    parse_args,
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


# ---------------------------------------------------------------------------
# M1.6: popular-film guarantee
# ---------------------------------------------------------------------------


def popular_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60 eligible films (en/fr/ko, 1950/2005), plus ineligible ones."""
    rows = []
    for i in range(1, 61):
        rows.append(
            make_movie(
                i,
                original_language="en" if i <= 35 else ("fr" if i <= 50 else "ko"),
                release_date=f"{1950 if i % 2 else 2005}-03-04",
                vote_count=20 + (i * 7) % 61,  # scrambled so low ids are not best
                popularity=float(i % 9),
            )
        )
    rows.append(make_movie(101, status="Planned"))
    rows.append(make_movie(102, runtime=10))
    rows.append(make_movie(103, vote_count=3))
    movies = frame(rows)
    genres = pd.DataFrame({"movie_id": [1], "genre_id": [18], "genre_name": ["Drama"]})
    # eligible films with the lowest vote counts (likely cut by stratification),
    # ineligible ones, and an id missing from the curated movies
    low = movies[movies["movie_id"] <= 60].nsmallest(8, "vote_count")["movie_id"]
    top_ids = [*[int(x) for x in low], 101, 102, 103, 999]
    top = pd.DataFrame(
        {"movie_id": top_ids, "popularity_rank": range(1, len(top_ids) + 1)}
    )
    return movies, genres, top


def test_guarantee_includes_every_eligible_top_popular_film() -> None:
    movies, genres, top = popular_inputs()
    params = CatalogParams(target_size=30, lang_groups_top_n=2, guarantee_popular=True)
    catalog, stats, _ = build_catalog(movies, genres, top, params, date(2026, 1, 2))
    eligible_top = set(top["movie_id"]) & set(range(1, 61))
    assert len(eligible_top) == 8
    assert eligible_top <= set(catalog["movie_id"])
    pop = catalog[catalog["selection"] == "popular"]
    assert set(pop["movie_id"]) == eligible_top
    assert stats["n_guaranteed"] == 8
    assert stats["n_stratified"] == 22
    # without the guarantee at least one of them would have been cut
    plain, _, _ = build_catalog(
        movies, genres, top, CatalogParams(target_size=30, lang_groups_top_n=2)
    )
    assert not eligible_top <= set(plain["movie_id"])


def test_ineligible_top_popular_ids_never_included() -> None:
    movies, genres, top = popular_inputs()
    params = CatalogParams(target_size=30, lang_groups_top_n=2, guarantee_popular=True)
    catalog, stats, report = build_catalog(movies, genres, top, params)
    assert not {101, 102, 103, 999} & set(catalog["movie_id"])
    assert stats["n_top_popular"] == 12
    assert stats["n_top_popular_not_eligible"] == 4
    assert stats["top_popular_not_eligible_by_reason"] == {
        "status == Released": 1,
        "runtime >= 40": 1,
        "vote_count >= 20": 1,
        NOT_IN_CURATED: 1,
    }
    assert "not eligible" in report
    assert "Guaranteed popular films" in report


def test_no_guarantee_reproduces_v1_selection() -> None:
    movies, genres, top = popular_inputs()
    params = CatalogParams(target_size=30, lang_groups_top_n=2, guarantee_popular=False)
    catalog, stats, _ = build_catalog(movies, genres, top, params)
    # reference: the v1 path, stratify over all eligible films
    eligible, _ = apply_eligibility(movies, params)
    grouped = assign_lang_groups(eligible, 2)
    expected, _ = stratify(grouped, 30, params.stratify_alpha)
    assert list(catalog["movie_id"]) == list(expected["movie_id"])
    assert list(catalog["bucket_rank"]) == list(expected["bucket_rank"])
    assert list(catalog["lang_group"]) == list(expected["lang_group"])
    assert (catalog["selection"] == "stratified").all()
    assert stats["n_guaranteed"] == 0
    assert stats["n_stratified"] == 30


def test_total_equals_target_when_pool_allows() -> None:
    movies, genres, top = popular_inputs()
    for target in (8, 9, 25, 59, 60):
        params = CatalogParams(
            target_size=target, lang_groups_top_n=2, guarantee_popular=True
        )
        catalog, _, _ = build_catalog(movies, genres, top, params)
        assert len(catalog) == target
        assert catalog["movie_id"].is_unique
    big, _, _ = build_catalog(
        movies, genres, top, CatalogParams(target_size=500, guarantee_popular=True)
    )
    assert len(big) == 60  # pool smaller than target: everything eligible


def test_guaranteed_exceeding_target_keeps_all_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    movies, genres, top = popular_inputs()
    for target in (8, 3):
        params = CatalogParams(
            target_size=target, lang_groups_top_n=2, guarantee_popular=True
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            catalog, stats, _ = build_catalog(movies, genres, top, params)
        assert len(catalog) == 8
        assert (catalog["selection"] == "popular").all()
        assert stats["n_stratified"] == 0
        assert "guaranteed popular films" in caplog.text


def test_selection_column_and_bucket_ranks() -> None:
    movies, genres, top = popular_inputs()
    params = CatalogParams(target_size=30, lang_groups_top_n=2, guarantee_popular=True)
    catalog, _, _ = build_catalog(movies, genres, top, params)
    assert list(catalog.columns) == CATALOG_COLUMNS
    assert CATALOG_COLUMNS[-1] == "selection"
    assert set(catalog["selection"]) == {"popular", "stratified"}
    assert catalog["movie_id"].is_monotonic_increasing
    # ranks within each bucket and selection group follow the shared ordering
    merged = catalog.merge(
        movies[["movie_id", "vote_count", "popularity"]], on="movie_id"
    )
    popular = merged[merged["selection"] == "popular"]
    for _, g in popular.groupby(["decade", "lang_group"]):
        by_order = g.sort_values(
            ["vote_count", "popularity", "movie_id"], ascending=[False, False, True]
        )
        assert list(by_order["bucket_rank"]) == list(range(1, len(g) + 1))
    # stratified ranks are among non-guaranteed films: ascending in the ordering
    strat = merged[merged["selection"] == "stratified"]
    for _, g in strat.groupby(["decade", "lang_group"]):
        by_order = g.sort_values(
            ["vote_count", "popularity", "movie_id"], ascending=[False, False, True]
        )
        assert list(by_order["bucket_rank"]) == sorted(by_order["bucket_rank"])
        assert list(by_order["bucket_rank"]) == list(range(1, len(g) + 1))


def test_compare_to_section_and_missing_path(tmp_path: Path) -> None:
    movies, genres, top = popular_inputs()
    old, _, _ = build_catalog(
        movies, genres, top, CatalogParams(target_size=30, lang_groups_top_n=2)
    )
    old_path = tmp_path / "old.parquet"
    old.to_parquet(old_path)
    mp, gp, tp = (tmp_path / f"{n}.parquet" for n in ("m", "g", "t"))
    movies.to_parquet(mp)
    genres.to_parquet(gp)
    top.to_parquet(tp)

    def run_main(compare: Path, rep: Path) -> None:
        rc = main(
            [
                "--movies", str(mp), "--genres", str(gp), "--top-popular", str(tp),
                "--out", str(tmp_path / "c.parquet"), "--stats", str(tmp_path / "s.json"),
                "--report", str(rep), "--version", "v1.1", "--target-size", "30",
                "--lang-groups-top-n", "2", "--guarantee-popular", "true",
                "--compare-to", str(compare),
            ]
        )  # fmt: skip
        assert rc == 0

    rep = tmp_path / "with.md"
    run_main(old_path, rep)
    text = rep.read_text()
    assert "## Change from v1" in text
    assert "Decade share" in text and "Language group share" in text
    assert "Top-popular list covered" in text
    assert "Guaranteed popular films" in text

    rep2 = tmp_path / "without.md"
    run_main(tmp_path / "nope.parquet", rep2)
    assert "## Change from" not in rep2.read_text()
    assert (tmp_path / "c.parquet").exists()


def test_guarantee_flag_forms() -> None:
    assert parse_args([]).guarantee_popular is False
    assert parse_args(["--guarantee-popular"]).guarantee_popular is True
    assert parse_args(["--guarantee-popular", "true"]).guarantee_popular is True
    assert parse_args(["--guarantee-popular", "false"]).guarantee_popular is False
    assert parse_args(["--no-guarantee-popular"]).guarantee_popular is False
