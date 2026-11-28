"""Eligibility filters and stratified selection of the catalog (milestone M1.3).

Reads the curated movies, applies the data-quality eligibility filters, then
caps films per (decade x original-language group) bucket so recent
English-language films do not dominate. Writes `catalog.parquet`, a stats JSON
and a Markdown report. Selection never uses `vote_average`; popularity and vote
count only break ties inside a bucket.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

OTHER_GROUP = "other"
DEFAULT_MOVIES = Path("data/curated/movies.parquet")
DEFAULT_GENRES = Path("data/curated/movie_genres.parquet")
DEFAULT_TOP_POPULAR = Path("data/interim/top_popular_ids.parquet")
DEFAULT_OUT = Path("data/curated/catalog.parquet")
DEFAULT_STATS = Path("data/curated/catalog_stats.json")
DEFAULT_REPORT_DIR = Path("docs/reports")
TARGET_RANGE = (10_000, 20_000)
CATALOG_COLUMNS = ["movie_id", "catalog_version", "decade", "lang_group", "bucket_rank"]

Bucket = tuple[int, str]


@dataclass(frozen=True)
class CatalogParams:
    version: str = "v1"
    target_size: int = 15_000
    min_runtime: int = 40
    min_year: int = 1920
    min_votes: int = 20
    lang_groups_top_n: int = 10
    stratify_alpha: float = 0.5


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def _nonempty_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return (text.notna() & (text != "")).fillna(False).astype(bool)


def apply_eligibility(
    movies: pd.DataFrame, params: CatalogParams
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the eligibility filters in order; return (eligible, funnel).

    The funnel lists one row per step with the counts before and after. The
    result gains `release_year` and `decade` columns.
    """
    df = movies.copy()
    parsed = pd.to_datetime(df["release_date"], format="%Y-%m-%d", errors="coerce")
    df["release_year"] = parsed.dt.year

    steps: list[tuple[str, pd.Series]] = [
        ("status == Released", df["status"] == "Released"),
        (f"runtime >= {params.min_runtime}", df["runtime"] >= params.min_runtime),
        ("overview present", _nonempty_text(df["overview"])),
        ("release date present and valid", parsed.notna()),
        (f"release year >= {params.min_year}", df["release_year"] >= params.min_year),
        ("poster present", _nonempty_text(df["poster_path"])),
        (f"vote_count >= {params.min_votes}", df["vote_count"] >= params.min_votes),
    ]

    funnel: list[dict[str, Any]] = [
        {"step": "input", "before": len(df), "after": len(df)}
    ]
    keep_all = pd.Series(True, index=df.index)
    for name, mask in steps:
        before = int(keep_all.sum())
        keep_all &= mask.fillna(False).astype(bool)
        after = int(keep_all.sum())
        funnel.append({"step": name, "before": before, "after": after})
        logger.info("eligibility %-35s %d -> %d", name, before, after)

    df = df[keep_all].copy()
    df["release_year"] = df["release_year"].astype("int64")
    df["decade"] = (df["release_year"] // 10 * 10).astype("int64")
    return df.reset_index(drop=True), funnel


# ---------------------------------------------------------------------------
# Language groups and stratification
# ---------------------------------------------------------------------------


def assign_lang_groups(eligible: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Add `lang_group`: the top_n most frequent languages keep their own group."""
    out = eligible.copy()
    counts = out["original_language"].value_counts()
    ranked = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    keep = {str(lang) for lang, _ in ranked[: max(top_n, 0)]}
    lang = out["original_language"].astype("string")
    out["lang_group"] = (
        lang.where(lang.isin(keep), OTHER_GROUP).fillna(OTHER_GROUP).astype(str)
    )
    return out


def compute_quotas(
    sizes: dict[Bucket, int], target: int, alpha: float
) -> dict[Bucket, int]:
    """Integer quota per bucket, summing to `target` (or to everything if smaller).

    quota_b = min(n_b, s * n_b**alpha), with the scale s found by bisection so
    the quotas sum to the target. Floors are topped up by largest fractional
    part (ties: larger bucket first, then bucket key).
    """
    total = sum(sizes.values())
    if total <= target:
        return dict(sizes)
    if target <= 0:
        return dict.fromkeys(sizes, 0)

    def raw(s: float) -> dict[Bucket, float]:
        return {k: min(float(n), s * float(n) ** alpha) for k, n in sizes.items()}

    lo, hi = 0.0, max(float(n) ** (1.0 - alpha) for n in sizes.values())
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(raw(mid).values()) <= target:
            lo = mid
        else:
            hi = mid
    quotas = raw(lo)
    floors = {k: min(sizes[k], math.floor(q + 1e-9)) for k, q in quotas.items()}
    remaining = target - sum(floors.values())
    order = sorted(sizes, key=lambda k: (-(quotas[k] - floors[k]), -sizes[k], k))
    while remaining > 0:
        progressed = False
        for k in order:
            if remaining == 0:
                break
            if floors[k] < sizes[k]:
                floors[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return floors


def stratify(
    eligible: pd.DataFrame, target: int, alpha: float
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Select films per bucket. Returns (selected, bucket table).

    `eligible` must have `decade` and `lang_group`. Within a bucket films are
    ordered by vote_count desc, popularity desc, movie_id asc. `selected` gets
    a 1-based `bucket_rank`.
    """
    ordered = eligible.sort_values(
        ["vote_count", "popularity", "movie_id"],
        ascending=[False, False, True],
        kind="stable",
    ).copy()
    ordered["bucket_rank"] = ordered.groupby(["decade", "lang_group"]).cumcount() + 1

    pairs = zip(ordered["decade"].tolist(), ordered["lang_group"].tolist(), strict=True)
    sizes: dict[Bucket, int] = {}
    for d, g in pairs:
        sizes[(int(d), str(g))] = sizes.get((int(d), str(g)), 0) + 1
    quotas = compute_quotas(sizes, target, alpha)

    quota_col = pd.Series(
        [
            quotas[(int(d), str(g))]
            for d, g in zip(ordered["decade"], ordered["lang_group"], strict=True)
        ],
        index=ordered.index,
    )
    selected = ordered[ordered["bucket_rank"] <= quota_col]
    selected = selected.sort_values("movie_id").reset_index(drop=True)

    buckets: list[dict[str, Any]] = [
        {
            "decade": d,
            "lang_group": g,
            "n_eligible": sizes[(d, g)],
            "quota": quotas[(d, g)],
        }
        for (d, g) in sorted(sizes)
    ]
    return selected, buckets


# ---------------------------------------------------------------------------
# Popularity overlap, report
# ---------------------------------------------------------------------------


def top_popular_overlap(
    catalog_ids: Sequence[int], top_ids: Sequence[int]
) -> dict[str, float | int]:
    """Share of catalog films in the top-popular list, and coverage of that list."""
    cat, top = set(catalog_ids), set(top_ids)
    inter = len(cat & top)
    return {
        "n_in_top_popular": inter,
        "share_in_top_popular": inter / len(cat) if cat else 0.0,
        "n_top_popular": len(top),
        "top_popular_covered": inter / len(top) if top else 0.0,
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _count_share_rows(counts: pd.Series, total: int) -> list[list[Any]]:
    return [
        [k, int(n), _pct(int(n) / total if total else 0.0)] for k, n in counts.items()
    ]


def render_report(
    selected: pd.DataFrame,
    genres: pd.DataFrame,
    overlap: dict[str, float | int],
    funnel: list[dict[str, Any]],
    params: CatalogParams,
    n_eligible: int,
    generated: date,
) -> str:
    """Render the Markdown report. `selected` has decade, lang_group, original_language."""
    n = len(selected)
    lo, hi = TARGET_RANGE
    verdict = "within" if lo <= n <= hi else "outside"
    g = genres[genres["movie_id"].isin(selected["movie_id"])]
    genre_counts = g.groupby("genre_name")["movie_id"].nunique()
    genre_counts = genre_counts.sort_index().sort_values(ascending=False, kind="stable")
    pivot = selected.pivot_table(
        index="decade",
        columns="lang_group",
        values="movie_id",
        aggfunc="count",
        fill_value=0,
    )
    totals = {str(c): int(t) for c, t in pivot.sum(axis=0).items()}
    cols = sorted(totals, key=lambda c: (c == OTHER_GROUP, -totals[c], c))
    pivot = pivot[cols].sort_index()
    matrix_rows = [
        [int(d), *[int(v) for v in row]]
        for d, row in zip(pivot.index, pivot.to_numpy(), strict=True)
    ]

    out: list[str] = [
        f"# Catalog {params.version}",
        "",
        f"- catalog_version: `{params.version}`",
        f"- generated: {generated.isoformat()}",
        "",
        "Candidates came from `/discover/movie` sliced by release year (the TMDB daily "
        f"export was blocked), keeping films with vote_count >= {params.min_votes}. "
        "The vote count filter is for data quality, not a quality judgement; "
        "selection never uses `vote_average`.",
        "",
        "## Final size",
        "",
        f"- Final size: **{n}** films ({verdict} the {lo}-{hi} target range; "
        f"target_size {params.target_size}).",
        f"- Eligible before stratification: {n_eligible}.",
        "",
        "## Eligibility funnel",
        "",
        _md_table(
            ["Step", "Before", "After", "Removed"],
            [
                [f["step"], f["before"], f["after"], f["before"] - f["after"]]
                for f in funnel
            ],
        ),
        "",
        "## Distribution by decade",
        "",
        _md_table(
            ["Decade", "Films", "Share"],
            _count_share_rows(selected["decade"].value_counts().sort_index(), n),
        ),
        "",
        "## Distribution by language group",
        "",
        _md_table(
            ["Language group", "Films", "Share"],
            _count_share_rows(selected["lang_group"].value_counts(), n),
        ),
        "",
        "### Top 15 original languages",
        "",
        _md_table(
            ["original_language", "Films", "Share"],
            _count_share_rows(selected["original_language"].value_counts().head(15), n),
        ),
        "",
        "## Distribution by genre",
        "",
        "A film with several genres counts once per genre, so shares sum to more than 100%.",
        "",
        _md_table(
            ["Genre", "Films", "Share of catalog"], _count_share_rows(genre_counts, n)
        ),
        "",
        "## Popularity overlap",
        "",
        f"- Catalog films in the top-{overlap['n_top_popular']} by TMDB popularity: "
        f"{overlap['n_in_top_popular']} "
        f"({_pct(float(overlap['share_in_top_popular']))} of the catalog).",
        "- Coverage of the top-popular list by the catalog: "
        f"{_pct(float(overlap['top_popular_covered']))}.",
        "",
        "## Decade x language group (selected films)",
        "",
        _md_table(["Decade", *map(str, cols)], matrix_rows),
        "",
        "## Stratification parameters",
        "",
        _md_table(["Parameter", "Value"], [[k, v] for k, v in asdict(params).items()]),
        "",
        "`stratify_alpha`: 0 gives equal caps per bucket, 1 is proportional to bucket size "
        "(no correction). quota = min(n_bucket, s * n_bucket^alpha).",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_catalog(
    movies: pd.DataFrame,
    genres: pd.DataFrame,
    top_ids: pd.DataFrame,
    params: CatalogParams,
    generated: date | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Return (catalog frame, stats dict, report markdown)."""
    eligible, funnel = apply_eligibility(movies, params)
    grouped = assign_lang_groups(eligible, params.lang_groups_top_n)
    selected, buckets = stratify(grouped, params.target_size, params.stratify_alpha)

    catalog = selected[["movie_id", "decade", "lang_group", "bucket_rank"]].copy()
    catalog["catalog_version"] = params.version
    catalog = catalog[CATALOG_COLUMNS].reset_index(drop=True)

    overlap = top_popular_overlap(
        catalog["movie_id"].tolist(), top_ids["movie_id"].tolist()
    )
    stats: dict[str, Any] = {
        "catalog_version": params.version,
        "funnel": funnel,
        "n_eligible": len(eligible),
        "final_size": len(catalog),
        "buckets": buckets,
        "params": asdict(params),
        **overlap,
    }
    report = render_report(
        selected,
        genres,
        overlap,
        funnel,
        params,
        len(eligible),
        generated or date.today(),
    )
    return catalog, stats, report


def run(
    params: CatalogParams,
    movies_path: Path = DEFAULT_MOVIES,
    genres_path: Path = DEFAULT_GENRES,
    top_path: Path = DEFAULT_TOP_POPULAR,
    out_path: Path = DEFAULT_OUT,
    stats_path: Path = DEFAULT_STATS,
    report_path: Path | None = None,
) -> dict[str, Any]:
    movies = pd.read_parquet(movies_path)
    genres = pd.read_parquet(genres_path)
    top_ids = pd.read_parquet(top_path)
    catalog, stats, report = build_catalog(movies, genres, top_ids, params)

    report_path = report_path or DEFAULT_REPORT_DIR / f"catalog_{params.version}.md"
    for p in (out_path, stats_path, report_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(out_path, index=False)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    logger.info("catalog %s: %d films -> %s", params.version, len(catalog), out_path)
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    d = CatalogParams()
    p = argparse.ArgumentParser(description="Build the eligible, stratified catalog.")
    p.add_argument("--version", default=d.version)
    p.add_argument("--target-size", type=int, default=d.target_size)
    p.add_argument("--min-runtime", type=int, default=d.min_runtime)
    p.add_argument("--min-year", type=int, default=d.min_year)
    p.add_argument("--min-votes", type=int, default=d.min_votes)
    p.add_argument("--lang-groups-top-n", type=int, default=d.lang_groups_top_n)
    p.add_argument("--stratify-alpha", type=float, default=d.stratify_alpha)
    p.add_argument("--movies", type=Path, default=DEFAULT_MOVIES)
    p.add_argument("--genres", type=Path, default=DEFAULT_GENRES)
    p.add_argument("--top-popular", type=Path, default=DEFAULT_TOP_POPULAR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="default: docs/reports/catalog_<version>.md",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = parse_args(argv)
    params = CatalogParams(
        version=a.version,
        target_size=a.target_size,
        min_runtime=a.min_runtime,
        min_year=a.min_year,
        min_votes=a.min_votes,
        lang_groups_top_n=a.lang_groups_top_n,
        stratify_alpha=a.stratify_alpha,
    )
    stats = run(params, a.movies, a.genres, a.top_popular, a.out, a.stats, a.report)
    print(
        f"catalog {params.version}: {stats['final_size']} films from {stats['n_eligible']} eligible"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
