"""Eligibility filters and stratified selection of the catalog (M1.3, M1.6).

Reads the curated movies, applies the data-quality eligibility filters, then
selects the catalog in two parts:

1. Popular-film guarantee (`guarantee_popular`, v1.1+): every eligible film whose
   movie_id is in the TMDB top-popular list is always included
   (`selection == "popular"`). With `guarantee_popular=False` this step is skipped
   and the selection is exactly the v1 one.
2. The remaining `target_size - n_guaranteed` slots are filled by capping films per
   (decade x original-language group) bucket so recent English-language films do
   not dominate (`selection == "stratified"`). Stratification runs over the
   non-guaranteed eligible pool only; language groups are still assigned over the
   full eligible set. If the guaranteed films already reach `target_size`, all of
   them are kept, none are added, and a warning is logged.

Writes `catalog.parquet`, a stats JSON and a Markdown report. Selection never uses
`vote_average`; popularity and vote count only break ties inside a bucket.

`catalog.parquet` columns: movie_id, catalog_version, decade, lang_group,
bucket_rank, selection. `bucket_rank` is the 1-based rank inside the film's
(decade, lang_group) bucket ordered by vote_count desc, popularity desc, movie_id
asc. For "popular" films it is ranked among the guaranteed films of the bucket
only; for "stratified" films it is ranked among the non-guaranteed eligible films
of the bucket (the pool that stratification sees; with `guarantee_popular=False`
that is all eligible films, as in v1).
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
CATALOG_COLUMNS = [
    "movie_id",
    "catalog_version",
    "decade",
    "lang_group",
    "bucket_rank",
    "selection",
]
SELECTION_POPULAR = "popular"
SELECTION_STRATIFIED = "stratified"
NOT_IN_CURATED = "not in curated movies"
ORDER_COLS = ["vote_count", "popularity", "movie_id"]
ORDER_ASC = [False, False, True]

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
    guarantee_popular: bool = False


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def _nonempty_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return (text.notna() & (text != "")).fillna(False).astype(bool)


def _eligibility_steps(
    movies: pd.DataFrame, params: CatalogParams
) -> tuple[pd.DataFrame, list[tuple[str, pd.Series]]]:
    """Copy of `movies` with `release_year`, plus the ordered (name, mask) filters."""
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
    return df, steps


def apply_eligibility(
    movies: pd.DataFrame, params: CatalogParams
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the eligibility filters in order; return (eligible, funnel).

    The funnel lists one row per step with the counts before and after. The
    result gains `release_year` and `decade` columns.
    """
    df, steps = _eligibility_steps(movies, params)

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


def first_failed_filter(
    movies: pd.DataFrame, params: CatalogParams, ids: Sequence[int]
) -> dict[str, int]:
    """Count `ids` that are not eligible, by the first eligibility filter they fail.

    Ids absent from `movies` are counted under "not in curated movies". Eligible
    ids are not counted.
    """
    df, steps = _eligibility_steps(movies, params)
    first: dict[int, str] = {}
    alive = pd.Series(True, index=df.index)
    for name, mask in steps:
        failed = alive & ~mask.fillna(False).astype(bool)
        first.update(dict.fromkeys(df.loc[failed, "movie_id"].astype(int), name))
        alive &= ~failed
    counts: dict[str, int] = {}
    known = set(df["movie_id"].astype(int))
    for mid in {int(i) for i in ids}:
        if mid not in known:
            reason = NOT_IN_CURATED
        elif mid in first:
            reason = first[mid]
        else:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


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


def _rank_in_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by vote_count desc, popularity desc, movie_id asc; add 1-based bucket_rank."""
    ordered = df.sort_values(ORDER_COLS, ascending=ORDER_ASC, kind="stable").copy()
    ordered["bucket_rank"] = ordered.groupby(["decade", "lang_group"]).cumcount() + 1
    return ordered


def select_films(
    grouped: pd.DataFrame,
    top_ids: Sequence[int],
    params: CatalogParams,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Select the catalog from the eligible films (with `decade`, `lang_group`).

    Returns (selected, bucket table). `selected` gains `bucket_rank` and
    `selection`, sorted by movie_id. The bucket table describes the
    stratification of the non-guaranteed pool.
    """
    if params.guarantee_popular:
        is_pop = grouped["movie_id"].isin(set(top_ids))
        popular = _rank_in_bucket(grouped[is_pop])
        pool = grouped[~is_pop]
    else:
        popular = grouped.iloc[0:0].assign(bucket_rank=pd.Series(dtype="int64"))
        pool = grouped
    popular = popular.assign(selection=SELECTION_POPULAR)

    remaining = params.target_size - len(popular)
    if params.guarantee_popular and remaining <= 0:
        logger.warning(
            "guaranteed popular films (%d) >= target_size (%d): keeping all of them, "
            "adding no stratified films",
            len(popular),
            params.target_size,
        )
    if remaining > 0 and len(pool) > 0:
        strat, buckets = stratify(pool, remaining, params.stratify_alpha)
    else:
        strat, buckets = _rank_in_bucket(pool).iloc[0:0], []
    strat = strat.assign(selection=SELECTION_STRATIFIED)

    parts = [part for part in (popular, strat) if len(part) > 0]
    selected = pd.concat(parts, ignore_index=True) if parts else popular
    selected = selected.sort_values("movie_id").reset_index(drop=True)
    return selected, buckets


def stratify(
    eligible: pd.DataFrame, target: int, alpha: float
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Select films per bucket. Returns (selected, bucket table).

    `eligible` must have `decade` and `lang_group`. Within a bucket films are
    ordered by vote_count desc, popularity desc, movie_id asc. `selected` gets
    a 1-based `bucket_rank`.
    """
    ordered = _rank_in_bucket(eligible)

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


def _selection_lines(selected: pd.DataFrame) -> list[str]:
    if "selection" not in selected.columns:
        return []
    counts = selected["selection"].value_counts()
    n_pop = int(counts.get(SELECTION_POPULAR, 0))
    n_strat = int(counts.get(SELECTION_STRATIFIED, 0))
    return [
        f"- Guaranteed popular films (`selection = popular`): **{n_pop}**; "
        f"stratified films (`selection = stratified`): **{n_strat}**.",
    ]


def _top_eligibility_lines(
    top_eligibility: dict[str, Any] | None, overlap: dict[str, float | int]
) -> list[str]:
    if top_eligibility is None:
        return []
    n_top = int(top_eligibility["n_top_popular"])
    n_not = int(top_eligibility["n_top_popular_not_eligible"])
    n_elig = n_top - n_not
    n_cov = int(overlap["n_in_top_popular"])
    lines = [
        f"- Top-popular ids that are eligible: {n_elig} of {n_top} "
        f"({_pct(n_elig / n_top if n_top else 0.0)}); in the catalog: {n_cov}.",
        f"- Top-popular ids that are not eligible: {n_not} "
        f"({_pct(n_not / n_top if n_top else 0.0)}), by first failed filter:",
    ]
    reasons = top_eligibility["top_popular_not_eligible_by_reason"]
    lines += [f"  - {name}: {cnt}" for name, cnt in reasons.items()]
    return lines


def _share_change_table(
    label: str, old: pd.Series, new: pd.Series, old_name: str, new_name: str
) -> str:
    n_old, n_new = len(old), len(new)
    c_old, c_new = old.value_counts(), new.value_counts()
    keys = sorted(set(c_old.index) | set(c_new.index), key=str)
    rows = []
    for k in keys:
        a, b = int(c_old.get(k, 0)), int(c_new.get(k, 0))
        sa = a / n_old if n_old else 0.0
        sb = b / n_new if n_new else 0.0
        rows.append([k, a, _pct(sa), b, _pct(sb), f"{(sb - sa) * 100:+.1f}"])
    return _md_table(
        [label, f"{old_name} films", f"{old_name} share", f"{new_name} films",
         f"{new_name} share", "Change (pp)"],
        rows,
    )  # fmt: skip


def _change_from_previous(
    selected: pd.DataFrame,
    previous: pd.DataFrame,
    overlap: dict[str, float | int],
    top_ids: Sequence[int],
    params: CatalogParams,
) -> list[str]:
    old_name = (
        str(previous["catalog_version"].iloc[0])
        if "catalog_version" in previous.columns and len(previous)
        else "previous"
    )
    new_name = params.version
    old_overlap = top_popular_overlap(previous["movie_id"].tolist(), list(top_ids))
    summary: list[list[Any]] = [
        ["Final size", len(previous), len(selected)],
        [
            "Top-popular films in catalog",
            old_overlap["n_in_top_popular"],
            overlap["n_in_top_popular"],
        ],
        [
            "Top-popular list covered",
            _pct(float(old_overlap["top_popular_covered"])),
            _pct(float(overlap["top_popular_covered"])),
        ],
        [
            "Share of catalog in top-popular list",
            _pct(float(old_overlap["share_in_top_popular"])),
            _pct(float(overlap["share_in_top_popular"])),
        ],
    ]
    return [
        f"## Change from {old_name}",
        "",
        f"Comparison of the previous catalog ({old_name}) with this one ({new_name}). "
        "Language groups are assigned over the full eligible set in both, so they "
        "are comparable. `pp` = percentage points.",
        "",
        _md_table(["Metric", old_name, new_name], summary),
        "",
        f"### Decade share, {old_name} vs {new_name}",
        "",
        _share_change_table(
            "Decade", previous["decade"], selected["decade"], old_name, new_name
        ),
        "",
        f"### Language group share, {old_name} vs {new_name}",
        "",
        _share_change_table(
            "Language group",
            previous["lang_group"],
            selected["lang_group"],
            old_name,
            new_name,
        ),
        "",
    ]


def render_report(
    selected: pd.DataFrame,
    genres: pd.DataFrame,
    overlap: dict[str, float | int],
    funnel: list[dict[str, Any]],
    params: CatalogParams,
    n_eligible: int,
    generated: date,
    top_ids: Sequence[int] = (),
    top_eligibility: dict[str, Any] | None = None,
    previous: pd.DataFrame | None = None,
) -> str:
    """Render the Markdown report. `selected` has decade, lang_group, original_language.

    `top_ids` and `top_eligibility` (optional) add the guarantee and coverage
    numbers; `previous` (optional old catalog frame) adds the "Change from"
    section.
    """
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
        *_selection_lines(selected),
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
        *_top_eligibility_lines(top_eligibility, overlap),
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
    if previous is not None:
        out += _change_from_previous(selected, previous, overlap, top_ids, params)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def top_popular_eligibility(
    movies: pd.DataFrame, params: CatalogParams, top_ids: Sequence[int]
) -> dict[str, Any]:
    """How many top-popular ids fail the eligibility filters, by first failed filter."""
    reasons = first_failed_filter(movies, params, top_ids)
    return {
        "n_top_popular": len({int(i) for i in top_ids}),
        "n_top_popular_not_eligible": sum(reasons.values()),
        "top_popular_not_eligible_by_reason": reasons,
    }


def build_catalog(
    movies: pd.DataFrame,
    genres: pd.DataFrame,
    top_ids: pd.DataFrame,
    params: CatalogParams,
    generated: date | None = None,
    previous: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Return (catalog frame, stats dict, report markdown).

    `previous` is an optional older catalog frame (movie_id, catalog_version,
    decade, lang_group, ...) for the "Change from" report section.
    """
    eligible, funnel = apply_eligibility(movies, params)
    grouped = assign_lang_groups(eligible, params.lang_groups_top_n)
    top_list = top_ids["movie_id"].tolist()
    selected, buckets = select_films(grouped, top_list, params)

    catalog = selected[["movie_id", "decade", "lang_group", "bucket_rank", "selection"]]
    catalog = catalog.assign(catalog_version=params.version)
    catalog = catalog[CATALOG_COLUMNS].reset_index(drop=True)

    overlap = top_popular_overlap(catalog["movie_id"].tolist(), top_list)
    top_elig = top_popular_eligibility(movies, params, top_list)
    n_guaranteed = int((catalog["selection"] == SELECTION_POPULAR).sum())
    stats: dict[str, Any] = {
        "catalog_version": params.version,
        "funnel": funnel,
        "n_eligible": len(eligible),
        "final_size": len(catalog),
        "n_guaranteed": n_guaranteed,
        "n_stratified": len(catalog) - n_guaranteed,
        "buckets": buckets,
        "params": asdict(params),
        **overlap,
        **top_elig,
    }
    report = render_report(
        selected,
        genres,
        overlap,
        funnel,
        params,
        len(eligible),
        generated or date.today(),
        top_list,
        top_elig,
        previous,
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
    compare_to: Path | None = None,
) -> dict[str, Any]:
    movies = pd.read_parquet(movies_path)
    genres = pd.read_parquet(genres_path)
    top_ids = pd.read_parquet(top_path)
    previous: pd.DataFrame | None = None
    if compare_to is not None:
        if compare_to.exists():
            previous = pd.read_parquet(compare_to)
        else:
            logger.warning(
                "--compare-to %s does not exist: skipping the change section",
                compare_to,
            )
    catalog, stats, report = build_catalog(
        movies, genres, top_ids, params, previous=previous
    )

    report_path = report_path or DEFAULT_REPORT_DIR / f"catalog_{params.version}.md"
    for p in (out_path, stats_path, report_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(out_path, index=False)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    logger.info("catalog %s: %d films -> %s", params.version, len(catalog), out_path)
    return stats


def _str2bool(value: str) -> bool:
    v = value.strip().lower()
    if v in {"1", "true", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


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
    p.add_argument(
        "--guarantee-popular",
        dest="guarantee_popular",
        type=_str2bool,
        nargs="?",
        const=True,
        default=d.guarantee_popular,
        metavar="{true,false}",
        help="always include eligible top-popular films (bare flag = true)",
    )
    p.add_argument(
        "--no-guarantee-popular",
        dest="guarantee_popular",
        action="store_false",
        help="v1 behaviour: stratify over all eligible films",
    )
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
    p.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="older catalog parquet; adds a 'Change from <version>' report section",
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
        guarantee_popular=a.guarantee_popular,
    )
    stats = run(
        params,
        a.movies,
        a.genres,
        a.top_popular,
        a.out,
        a.stats,
        a.report,
        a.compare_to,
    )
    print(
        f"catalog {params.version}: {stats['final_size']} films from {stats['n_eligible']} "
        f"eligible ({stats['n_guaranteed']} popular, {stats['n_stratified']} stratified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
