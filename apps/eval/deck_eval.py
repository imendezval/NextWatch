"""Phase 5 deck evaluation and tuning harness (E004 history, E005 discovery,
E006 mixer).

One module that builds the deck policies, tunes their weights on the tune half
of the sampled MovieLens users only, and reports every method side by side on
the report half, with bootstrap CIs, long-tail numbers and user cohorts.

    python -m apps.eval.deck_eval tune     # tune half only; writes deck_tuning.json
    python -m apps.eval.deck_eval report   # report half only; writes deck_metrics.json

`tune` never writes params.yaml: it prints the chosen values as a YAML snippet
for a human to paste. `report` reads every weight from params.yaml.

All numbers come from MovieLens (research use only) and the weights are tuned
on MovieLens; every table and JSON says so. Popularity is today's TMDB
popularity, which favours films still famous now.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from apps.eval.evaluate import (
    LICENCE,
    MODES,
    EXIT_MISSING_INPUT,
    EXIT_USAGE,
    EvalParams,
    PolicyResult,
    build_policies,
    clean_nan,
    evaluate_users,
    format_cohort_table,
    format_deck_table,
    git_commit,
    prepare_users,
    sample_users,
    split_users,
    summarize,
)
from apps.eval.metrics import cohort_labels, cohort_thresholds, user_pop_score
from apps.eval.seed_lists import replace_block
from apps.eval.simulator import SimUser
from apps.features.io import ItemVectors, load_item_vectors, normalized_rows
from apps.recsys.deck.discovery import DiscoveryParams, DiscoverySource
from apps.recsys.deck.explore import ExploreParams, ExploreSource
from apps.recsys.deck.history import HistoryParams, HistorySource
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.deck.mixer import build_deck_policy
from apps.recsys.deck.niche import NicheParams
from apps.recsys.deck.profile import ProfileParams
from apps.recsys.items import ItemIndex
from apps.recsys.policy import LIKE_ACTIONS, Action, Policy, UserState

logger = logging.getLogger(__name__)

NOTE_LICENCE = (
    f"{LICENCE}; weights tuned on MovieLens (research licence). "
    "popularity = today's TMDB popularity, which favours films still famous now."
)
HISTORY_TOL = 0.01  # history_yield points (per 100 cards) counted as a tie
DISCOVERY_TOL = 0.0005  # recall@k counted as a tie
HISTORY_COORDS = ("w_sim", "w_coll", "w_people", "w_era")
E005_POLICIES = (
    "popularity",
    "knn-tfidf",
    "history",
    "discovery-lowpop",
    "discovery",
    "discovery-niche",
)
REPORT_POLICIES = (*E005_POLICIES, "explore", "deck-fixed", "deck-v1")
E004_POLICIES = ("popularity", "knn-tfidf", "history")
E006_POLICIES = (
    "popularity",
    "knn-tfidf",
    "history",
    "discovery",
    "explore",
    "deck-fixed",
    "deck-v1",
)
E006_COHORT_POLICIES = ("popularity", "knn-tfidf", "discovery", "deck-fixed", "deck-v1")
E006_DECKS = ("deck-v1", "deck-fixed")  # the two mixes the M5.4 bar compares
HISTORY_FRACTION = 0.9  # M5.4: history_yield >= this x popularity's
BASELINES = ("popularity", "knn-tfidf")
DEFAULT_OUT = {
    "tune": Path("data/eval/deck_tuning.json"),
    "report": Path("data/eval/deck_metrics.json"),
}
THREADS_PER_WORKER = 1


# ---- parameters ------------------------------------------------------------


def _grid(cfg: Mapping[str, Any], key: str, where: str) -> tuple[float, ...]:
    raw = cfg.get(key)
    if not isinstance(raw, list | tuple) or not raw:
        raise ValueError(f"{where}.{key} must be a non-empty list")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int | float) or v < 0:
            raise ValueError(f"{where}.{key} holds a bad value {v!r}")
        out.append(float(v))
    return tuple(out)


@dataclass(frozen=True)
class TuneParams:
    """The `deck_tune` section of params.yaml."""

    jobs: int
    history: dict[str, tuple[float, ...]]
    min_coverage_ratio: float
    w_pop: tuple[float, ...]
    alpha: tuple[float, ...]
    min_coverage: float
    beta: tuple[float, ...]
    low_w_pop: float
    extra_round: bool
    superstar_threshold: float | None
    w_superstar: tuple[float, ...]
    w_meh: tuple[float, ...]

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> TuneParams:
        jobs = cfg.get("jobs", 1)
        if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
            raise ValueError("deck_tune.jobs must be an int >= 1")
        hist = cfg["history"]
        disc = cfg["discovery"]
        niche = cfg["niche"]
        beta = _grid(niche, "beta", "deck_tune.niche")
        if any(b > 1.0 for b in beta):
            raise ValueError("deck_tune.niche.beta values must be in [0, 1]")
        low = float(cfg["compare"]["low_w_pop"])
        if low < 0:
            raise ValueError("deck_tune.compare.low_w_pop must be >= 0")
        star = cfg.get("superstar_threshold")
        if star is not None and (
            isinstance(star, bool) or not isinstance(star, int | float) or star <= 0
        ):
            raise ValueError("deck_tune.superstar_threshold must be null or > 0")
        ratings = cfg["ratings"]
        return cls(
            jobs=jobs,
            history={c: _grid(hist, c, "deck_tune.history") for c in HISTORY_COORDS},
            min_coverage_ratio=float(hist["min_coverage_ratio"]),
            w_pop=_grid(disc, "w_pop", "deck_tune.discovery"),
            alpha=_grid(disc, "alpha", "deck_tune.discovery"),
            min_coverage=float(disc["min_coverage"]),
            beta=beta,
            low_w_pop=low,
            extra_round=bool(cfg.get("extra_round", False)),
            superstar_threshold=None if star is None else float(star),
            w_superstar=_grid(ratings, "w_superstar", "deck_tune.ratings"),
            w_meh=_grid(ratings, "w_meh", "deck_tune.ratings"),
        )


# ---- context ---------------------------------------------------------------


@dataclass
class DeckContext:
    """Everything built once per run; read-only afterwards.

    users: the sampled users (sorted by user_id); tune / report are the
    disjoint halves of it. cohorts come from the whole sample, so a user's
    label does not depend on the split.
    """

    items: ItemIndex
    vectors: ItemVectors
    Xn: sp.csr_matrix
    meta: ItemMeta
    params: EvalParams
    deck_cfg: dict[str, Any]
    tune_params: TuneParams
    recsys_cfg: dict[str, Any]
    users: list[SimUser]
    tune: list[SimUser]
    report: list[SimUser]
    label_of: dict[int, str]
    thresholds: tuple[float, float]
    drops: dict[str, int]
    manifest: dict[str, Any]
    n_usable: int
    jobs: int = 1
    curated_dir: Path = Path("data/curated")

    @property
    def n_catalog(self) -> int:
        return int(len(self.items.movie_ids))


def build_context(
    params_path: Path,
    interactions_path: Path,
    curated_dir: Path,
    features_dir: Path,
    jobs: int | None = None,
) -> DeckContext:
    """Load the catalog, vectors, metadata and users, and split the users."""
    cfg = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    tune_params = TuneParams.from_cfg(cfg["deck_tune"])
    # The deck eval labels a pre-cutoff rating >= the threshold as Superstar;
    # the `evaluate` stage never sets it.
    params = replace(
        EvalParams.from_cfg(cfg["eval"]),
        superstar_threshold=tune_params.superstar_threshold,
    )
    if jobs is not None and jobs < 1:
        raise ValueError("--jobs must be >= 1")
    items = ItemIndex.from_paths(
        curated_dir / "catalog.parquet",
        curated_dir / "movies.parquet",
        curated_dir / "movie_genres.parquet",
    )
    manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = load_item_vectors(
        features_dir / "item_vectors.npz",
        features_dir / "manifest.json",
        cfg["features"]["weights"],
    )
    Xn = normalized_rows(vectors.X)
    meta = ItemMeta.from_paths(items, curated_dir)
    usable, drops = prepare_users(pd.read_parquet(interactions_path), items, params)
    sampled = sample_users(usable, params.n_users, params.seed)
    scores = [user_pop_score(u, items, params.like_threshold) for u in sampled]
    label_of = dict(
        zip((u.user_id for u in sampled), cohort_labels(scores), strict=True)
    )
    tune, report = split_users(sampled, params.split_frac, params.seed)
    return DeckContext(
        items=items,
        vectors=vectors,
        Xn=Xn,
        meta=meta,
        params=params,
        deck_cfg=dict(cfg["deck"]),
        tune_params=tune_params,
        recsys_cfg=dict(cfg.get("recsys", {})),
        users=sampled,
        tune=tune,
        report=report,
        label_of=label_of,
        thresholds=cohort_thresholds(scores),
        drops=drops,
        manifest=manifest,
        n_usable=len(usable),
        jobs=jobs if jobs is not None else tune_params.jobs,
        curated_dir=curated_dir,
    )


# ---- policies --------------------------------------------------------------


def _baseline(name: str, ctx: DeckContext, deck_cfg: Mapping[str, Any]) -> Policy:
    """popularity and knn-tfidf, built exactly as `evaluate.build_policies`."""
    return build_policies([name], ctx.items, ctx.vectors, None, None, ctx.recsys_cfg)[
        name
    ]


def _history(ctx: DeckContext, deck_cfg: Mapping[str, Any]) -> Policy:
    return HistorySource(
        ctx.items, ctx.Xn, ctx.meta, HistoryParams.from_cfg(deck_cfg["history"])
    )


def _discovery_source(
    ctx: DeckContext,
    deck_cfg: Mapping[str, Any],
    name: str,
    w_pop: float | None = None,
    niche: bool = False,
) -> DiscoverySource:
    disc = dict(deck_cfg["discovery"])
    if w_pop is not None:
        disc["w_pop"] = w_pop
    niche_cfg = {**deck_cfg.get("niche", {}), "enabled": niche}
    return DiscoverySource(
        ctx.items,
        ctx.Xn,
        DiscoveryParams.from_cfg(disc),
        ProfileParams.from_cfg(deck_cfg["profile"]),
        NicheParams.from_cfg(niche_cfg),
        name=name,
        seed=int(deck_cfg.get("seed", 0)),
    )


def _explore(ctx: DeckContext, deck_cfg: Mapping[str, Any]) -> Policy:
    return ExploreSource(
        ctx.items,
        ctx.meta,
        ExploreParams.from_cfg(deck_cfg.get("explore", {})),
        seed=int(deck_cfg.get("seed", 0)),
    )


def _deck(ctx: DeckContext, deck_cfg: Mapping[str, Any], adaptive: bool) -> Policy:
    """The full deck, built by the mixer's own factory (no mixer logic here)."""
    return build_deck_policy(ctx.items, ctx.Xn, ctx.meta, deck_cfg, adaptive=adaptive)


PolicyBuilder = Callable[[DeckContext, Mapping[str, Any]], Policy]

POLICY_BUILDERS: dict[str, PolicyBuilder] = {
    "popularity": lambda ctx, cfg: _baseline("popularity", ctx, cfg),
    "knn-tfidf": lambda ctx, cfg: _baseline("knn-tfidf", ctx, cfg),
    "history": _history,
    "discovery": lambda ctx, cfg: _discovery_source(ctx, cfg, "discovery"),
    "discovery-lowpop": lambda ctx, cfg: _discovery_source(
        ctx, cfg, "discovery-lowpop", w_pop=ctx.tune_params.low_w_pop
    ),
    "discovery-niche": lambda ctx, cfg: _discovery_source(
        ctx, cfg, "discovery-niche", niche=True
    ),
    "explore": _explore,
    "deck-fixed": lambda ctx, cfg: _deck(ctx, cfg, adaptive=False),
    "deck-v1": lambda ctx, cfg: _deck(ctx, cfg, adaptive=True),
}


def build_policy(name: str, ctx: DeckContext, deck_cfg: Mapping[str, Any]) -> Policy:
    """One policy by name, from a `deck` config mapping.

    `discovery` and `discovery-lowpop` always have niche weighting off, whatever
    `deck.niche.enabled` says, so the side-by-side table stays comparable;
    `discovery-niche` has it on with `deck.niche`.
    """
    if name not in POLICY_BUILDERS:
        raise ValueError(
            f"unknown deck policy {name!r}; known: {list(POLICY_BUILDERS)}"
        )
    return POLICY_BUILDERS[name](ctx, deck_cfg)


# ---- running ---------------------------------------------------------------

# Read by forked workers; set before the pool starts so nothing big is pickled.
_WORK: dict[str, Any] = {}


def _worker_init() -> None:
    threadpool_limits(THREADS_PER_WORKER)


def _work(span: tuple[int, int]) -> dict[str, PolicyResult]:
    a, b = span
    w = _WORK
    return evaluate_users(
        w["policies"], w["users"][a:b], w["items"], w["ild"], w["params"], w["modes"]
    )


def _chunks(n: int, parts: int) -> list[tuple[int, int]]:
    """Contiguous (start, stop) spans covering range(n), as even as possible."""
    parts = max(1, min(parts, n))
    bounds = [round(i * n / parts) for i in range(parts + 1)]
    return [(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if b > a]


def _evaluate(
    ctx: DeckContext,
    policies: Mapping[str, Policy],
    users: Sequence[SimUser],
    params: EvalParams,
    modes: Sequence[str],
) -> dict[str, PolicyResult]:
    if ctx.jobs <= 1 or len(users) < 2:
        # One OpenMP thread keeps k-means reproducible across thread counts.
        with threadpool_limits(1, user_api="openmp"):
            return evaluate_users(policies, users, ctx.items, ctx.Xn, params, modes)
    _WORK.update(
        policies=policies,
        users=users,
        items=ctx.items,
        ild=ctx.Xn,
        params=params,
        modes=modes,
    )
    try:
        mp = multiprocessing.get_context("fork")
        spans = _chunks(len(users), 4 * ctx.jobs)
        with mp.Pool(ctx.jobs, initializer=_worker_init) as pool:
            parts = pool.map(_work, spans)
    finally:
        _WORK.clear()
    merged = {name: PolicyResult([], [], [], []) for name in policies}
    for part in parts:
        for name, res in part.items():
            m = merged[name]
            m.session.extend(res.session)
            m.ranking.extend(res.ranking)
            m.session_lists.extend(res.session_lists)
            m.ranking_lists.extend(res.ranking_lists)
    return merged


def run(
    ctx: DeckContext,
    policies: Mapping[str, Policy],
    users: Sequence[SimUser],
    modes: Sequence[str] = MODES,
) -> dict[str, Any]:
    """Evaluate `policies` on `users` for `eval.deck_rounds` session rounds.

    Returns `evaluate.summarize` output with user cohorts. With `ctx.jobs > 1`
    contiguous chunks of users run in forked workers and are concatenated in
    user order, so the summary is identical to `jobs == 1`.
    """
    params = replace(ctx.params, n_rounds=ctx.params.deck_rounds)
    results = _evaluate(ctx, policies, users, params, modes)
    cohorts = [ctx.label_of[u.user_id] for u in users]
    return summarize(results, ctx.n_catalog, params, cohorts)


# ---- selection logic (pure) --------------------------------------------------


@dataclass(frozen=True)
class Score:
    """What the search sees of one config.

    objective: the number to maximise (NaN is never feasible).
    feasible: passes the coverage floor.
    tiebreak: secondary number (higher wins among ties); NaN counts as -inf.
    """

    objective: float
    feasible: bool
    tiebreak: float = float("-inf")


def pick_best(scores: Sequence[Score], tol: float) -> int | None:
    """Index of the best feasible score, or None when none is feasible.

    Scores whose objective is within `tol` of the best feasible objective tie;
    among them the highest tiebreak wins, then the earliest index.
    """
    ok = [i for i, s in enumerate(scores) if s.feasible and not math.isnan(s.objective)]
    if not ok:
        return None
    top = max(scores[i].objective for i in ok)
    best: int | None = None
    best_tb = float("-inf")
    for i in ok:
        if top - scores[i].objective > tol + 1e-12:
            continue
        tb = scores[i].tiebreak
        tb = float("-inf") if math.isnan(tb) else tb
        if best is None or tb > best_tb:
            best, best_tb = i, tb
    return best


def select(
    configs: Sequence[Mapping[str, Any]],
    score: Callable[[Mapping[str, Any]], Score],
    tol: float,
    beat: Score | None = None,
) -> int | None:
    """Index into `configs` of the best one, or None.

    With `beat`, only configs that are feasible and strictly better than
    `beat.objective` (an infeasible `beat` is beaten by any feasible config)
    are considered.
    """
    scores = [score(c) for c in configs]
    idx = list(range(len(configs)))
    if beat is not None:
        floor = beat.objective if beat.feasible else float("-inf")
        idx = [
            i
            for i in idx
            if scores[i].feasible
            and not math.isnan(scores[i].objective)
            and scores[i].objective > floor
        ]
    pick = pick_best([scores[i] for i in idx], tol)
    return None if pick is None else idx[pick]


def widen(v: float) -> list[float]:
    """The wider grid around a chosen value: {0, v/2, v, 1.5v, 2v, 3v}, sorted,
    deduplicated, rounded to 3 decimals."""
    return sorted({round(x, 3) for x in (0.0, v / 2, v, 1.5 * v, 2 * v, 3 * v)})


def coordinate_ascent(
    start: Mapping[str, float],
    grids: Mapping[str, Sequence[float]],
    score: Callable[[Mapping[str, Any]], Score],
    tol: float,
    widen_grids: bool = False,
) -> dict[str, float]:
    """Coordinate ascent over `grids`, coordinates in the order of `grids`.

    First pass (`widen_grids` False): for each coordinate, every grid value is
    tried with the others held; the best feasible one is kept (ties by
    `pick_best`); with none feasible the current value stays. Extra pass
    (`widen_grids` True): each coordinate is tried on `widen(value)` and a new
    value is kept only if it strictly improves the objective.
    """
    current = dict(start)
    for coord, grid in grids.items():
        values = widen(current[coord]) if widen_grids else list(grid)
        configs = [{**current, coord: v} for v in values]
        beat = score(current) if widen_grids else None
        pick = select(configs, score, tol, beat)
        if pick is not None:
            current[coord] = values[pick]
    return current


class Searcher:
    """Memoised config evaluation that records every distinct config in order.

    `evaluate(config)` returns a summary entry (as `summarize`), `to_score` maps
    it to a `Score`. `stage` labels the trials recorded from now on.
    """

    def __init__(
        self,
        label: str,
        evaluate: Callable[[Mapping[str, Any]], dict[str, Any]],
        to_score: Callable[[dict[str, Any]], Score],
    ) -> None:
        self.label = label
        self._evaluate = evaluate
        self._to_score = to_score
        self.stage = "params.yaml"
        self.trials: list[dict[str, Any]] = []
        self.entries: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
        self._scores: dict[tuple[tuple[str, Any], ...], Score] = {}

    @staticmethod
    def key(config: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted(config.items()))

    def entry(self, config: Mapping[str, Any]) -> dict[str, Any]:
        self(config)
        return self.entries[self.key(config)]

    def __call__(self, config: Mapping[str, Any]) -> Score:
        k = self.key(config)
        if k not in self._scores:
            started = time.perf_counter()
            entry = self._evaluate(config)
            score = self._to_score(entry)
            self.entries[k] = entry
            self._scores[k] = score
            self.trials.append(
                {
                    "stage": self.stage,
                    "config": dict(config),
                    "objective": score.objective,
                    "feasible": score.feasible,
                    "tiebreak": score.tiebreak,
                    "metrics": key_metrics(entry),
                }
            )
            logger.info(
                "%s #%d [%s] %s -> objective %.4f feasible %s (%.1fs)",
                self.label,
                len(self.trials),
                self.stage,
                dict(config),
                score.objective,
                score.feasible,
                time.perf_counter() - started,
            )
        return self._scores[k]


# ---- tuning ----------------------------------------------------------------


def _mean(block: Mapping[str, Any], key: str) -> float:
    stat = block.get(key)
    if not isinstance(stat, Mapping) or stat.get("mean") is None:
        return float("nan")
    return float(stat["mean"])


def _num(x: Any) -> float:
    return float("nan") if x is None else float(x)


def key_metrics(entry: Mapping[str, Any]) -> dict[str, float]:
    """Flat means of the numbers the tables and the search look at."""
    s, r = entry["session"], entry["ranking"]
    return {
        "history_yield": _mean(s, "history_yield"),
        "watchlist_yield": _mean(s, "watchlist_yield"),
        "tail_watchlist_yield": _mean(s, "tail_watchlist_yield"),
        "pop_pct_session": _mean(s, "pop_pct"),
        "coverage_session": _num(entry.get("coverage_session")),
        "recall_at_k": _mean(r, "recall_at_k"),
        "hit_rate_at_k": _mean(r, "hit_rate_at_k"),
        "tail_recall_at_k": _mean(r, "tail_recall_at_k"),
        "coverage_ranking": _num(entry.get("coverage_ranking")),
    }


def _with(deck_cfg: Mapping[str, Any], **sections: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of the deck config with `sections` merged key by key."""
    out = dict(deck_cfg)
    for name, values in sections.items():
        out[name] = {**deck_cfg.get(name, {}), **values}
    return out


def tune_history(
    ctx: DeckContext, baselines: Mapping[str, Any]
) -> tuple[dict[str, Any], Searcher]:
    """Coordinate ascent over the history boosts (tune half; both modes)."""
    tp = ctx.tune_params
    pop_cov = _num(baselines["popularity"]["coverage_session"])
    floor = tp.min_coverage_ratio * pop_cov

    def evaluate(cfg: Mapping[str, Any]) -> dict[str, Any]:
        policy = build_policy("history", ctx, _with(ctx.deck_cfg, history=cfg))
        out: dict[str, Any] = run(ctx, {"history": policy}, ctx.tune, MODES)["history"]
        return out

    def to_score(entry: dict[str, Any]) -> Score:
        m = key_metrics(entry)
        cov = m["coverage_session"]
        return Score(
            m["history_yield"],
            not math.isnan(cov) and cov >= floor,
            m["tail_recall_at_k"],
        )

    search = Searcher("history", evaluate, to_score)
    start = {c: float(ctx.deck_cfg["history"][c]) for c in HISTORY_COORDS}
    grids = {c: tp.history[c] for c in HISTORY_COORDS}
    search.stage = "params.yaml"
    start_score = search(start)
    search.stage = "pass 1"
    chosen = coordinate_ascent(start, grids, search, HISTORY_TOL)
    if tp.extra_round:
        search.stage = "extra"
        chosen = coordinate_ascent(chosen, grids, search, HISTORY_TOL, widen_grids=True)
    final = search(chosen)
    result = {
        "start": start,
        "start_objective": start_score.objective,
        "start_feasible": start_score.feasible,
        "coverage_floor": floor,
        "popularity_coverage_session": pop_cov,
        "min_coverage_ratio": tp.min_coverage_ratio,
        "chosen": chosen,
        "chosen_objective": final.objective,
        "chosen_feasible": final.feasible,
        "chosen_metrics": key_metrics(search.entry(chosen)),
        "n_configs": len(search.trials),
        "trials": search.trials,
    }
    return result, search


def _disc_config(
    w_pop: float, alpha: float, max_k: int, likes: int
) -> dict[str, float | int]:
    return {"w_pop": w_pop, "alpha": alpha, "max_k": max_k, "likes_per_interest": likes}


def _disc_cfg(ctx: DeckContext, cfg: Mapping[str, Any]) -> dict[str, Any]:
    return _with(
        ctx.deck_cfg,
        discovery={"w_pop": cfg["w_pop"], "alpha": cfg["alpha"]},
        profile={
            "max_k": int(cfg["max_k"]),
            "likes_per_interest": int(cfg["likes_per_interest"]),
        },
    )


def tune_discovery(ctx: DeckContext) -> tuple[dict[str, Any], Searcher]:
    """Full w_pop x alpha grid, then the optional wider round (ranking mode)."""
    tp = ctx.tune_params
    base_k = int(ctx.deck_cfg["profile"]["max_k"])
    base_likes = int(ctx.deck_cfg["profile"]["likes_per_interest"])

    def evaluate(cfg: Mapping[str, Any]) -> dict[str, Any]:
        policy = build_policy("discovery", ctx, _disc_cfg(ctx, cfg))
        out: dict[str, Any] = run(ctx, {"discovery": policy}, ctx.tune, ("ranking",))[
            "discovery"
        ]
        return out

    def to_score(entry: dict[str, Any]) -> Score:
        m = key_metrics(entry)
        cov = m["coverage_ranking"]
        return Score(
            m["recall_at_k"],
            not math.isnan(cov) and cov >= tp.min_coverage,
            m["tail_recall_at_k"],
        )

    search = Searcher("discovery", evaluate, to_score)
    start = _disc_config(
        float(ctx.deck_cfg["discovery"]["w_pop"]),
        float(ctx.deck_cfg["discovery"]["alpha"]),
        base_k,
        base_likes,
    )
    search.stage = "params.yaml"
    search(start)
    search.stage = "grid"
    # Ties go to the lower w_pop, then the earlier alpha: order by w_pop first.
    configs = [
        _disc_config(w, a, base_k, base_likes)
        for w, a in sorted(product(tp.w_pop, tp.alpha), key=lambda p: p[0])
    ]
    pick = select(configs, search, DISCOVERY_TOL)
    chosen = configs[pick] if pick is not None else dict(start)
    grid_feasible = pick is not None
    if tp.extra_round and grid_feasible:
        search.stage = "extra: w_pop x alpha"
        w, a = float(chosen["w_pop"]), float(chosen["alpha"])
        near = [
            _disc_config(x, y, base_k, base_likes)
            for x, y in sorted(
                product(
                    sorted({round(v, 3) for v in (w / 2, w, 1.5 * w)}),
                    sorted({round(v, 3) for v in (a / 2, a, 2 * a)}),
                ),
                key=lambda p: p[0],
            )
        ]
        pick2 = select(near, search, DISCOVERY_TOL, beat=search(chosen))
        if pick2 is not None:
            chosen = near[pick2]
        search.stage = "extra: profile"
        prof = [
            _disc_config(float(chosen["w_pop"]), float(chosen["alpha"]), k, n)
            for k, n in product((3, 5, 8), (3, 5, 10))
        ]
        pick3 = select(prof, search, DISCOVERY_TOL, beat=search(chosen))
        if pick3 is not None:
            chosen = prof[pick3]
    final = search(chosen)
    result = {
        "start": start,
        "min_coverage": tp.min_coverage,
        "grid_feasible": grid_feasible,
        "chosen": chosen,
        "chosen_objective": final.objective,
        "chosen_feasible": final.feasible,
        "chosen_metrics": key_metrics(search.entry(chosen)),
        "n_configs": len(search.trials),
        "trials": search.trials,
    }
    return result, search


def choose_beta(
    betas: Sequence[float],
    niche_tail: Sequence[float],
    mainstream_recall: Sequence[float],
    floor: float,
) -> int | None:
    """Index of the beta with the best niche-cohort tail recall among those
    whose mainstream-cohort recall is at least `floor`; ties go to the earlier
    beta; None when no beta is feasible."""
    scores = [
        Score(t, not math.isnan(r) and not math.isnan(floor) and r >= floor)
        for t, r in zip(niche_tail, mainstream_recall, strict=True)
    ]
    assert len(scores) == len(betas)
    return pick_best(scores, 0.0)


def _cohort_stat(entry: Mapping[str, Any], cohort: str, key: str) -> dict[str, Any]:
    block = entry.get("cohorts", {}).get(cohort, {}).get("ranking", {})
    stat = block.get(key)
    return dict(stat) if isinstance(stat, Mapping) else {}


def _cohort_mean(entry: Mapping[str, Any], cohort: str, key: str) -> float:
    return _mean({key: _cohort_stat(entry, cohort, key)}, key)


def tune_niche(
    ctx: DeckContext,
    chosen_discovery: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Beta grid on top of the tuned discovery weights (ranking mode, cohorts).

    `profile`: extra `deck.profile` values (the chosen rating weights)."""
    deck_cfg = _with(_disc_cfg(ctx, chosen_discovery), profile=profile or {})

    def ranking(name: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
        policy = build_policy(name, ctx, cfg)
        out: dict[str, Any] = run(ctx, {name: policy}, ctx.tune, ("ranking",))[name]
        return out

    off = ranking("discovery", deck_cfg)
    main_off = _cohort_stat(off, "mainstream", "recall_at_k")
    floor = _num(main_off.get("ci_low"))
    rows: list[dict[str, Any]] = []
    tails: list[float] = []
    mains: list[float] = []
    for beta in ctx.tune_params.beta:
        entry = ranking("discovery-niche", _with(deck_cfg, niche={"beta": beta}))
        main = _cohort_mean(entry, "mainstream", "recall_at_k")
        tail = _cohort_mean(entry, "niche", "tail_recall_at_k")
        tails.append(tail)
        mains.append(main)
        rows.append(_niche_row(beta, entry))
        logger.info(
            "niche beta %s: niche tail %.4f mainstream recall %.4f", beta, tail, main
        )
    pick = choose_beta(ctx.tune_params.beta, tails, mains, floor)
    for i, row in enumerate(rows):
        row["feasible"] = (
            not math.isnan(mains[i]) and not math.isnan(floor) and mains[i] >= floor
        )
    return {
        "off": _niche_row(None, off),
        "mainstream_recall_floor": floor,
        "rows": rows,
        "chosen_beta": None if pick is None else ctx.tune_params.beta[pick],
        "improves_niche_tail": (
            pick is not None
            and tails[pick] > _niche_row(None, off)["niche_tail_recall"]
        ),
        "note": (
            "no beta keeps the mainstream-cohort recall at or above the niche-off "
            "CI low; niche weighting stays off"
            if pick is None
            else "chosen by niche-cohort tail_recall_at_k"
        ),
    }


def _niche_row(beta: float | None, entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "beta": beta,
        "mainstream_recall": _cohort_mean(entry, "mainstream", "recall_at_k"),
        "niche_recall": _cohort_mean(entry, "niche", "recall_at_k"),
        "niche_tail_recall": _cohort_mean(entry, "niche", "tail_recall_at_k"),
        "recall_at_k": _mean(entry["ranking"], "recall_at_k"),
        "tail_recall_at_k": _mean(entry["ranking"], "tail_recall_at_k"),
        "coverage_ranking": _num(entry.get("coverage_ranking")),
    }


RATINGS_PRIOR = "owner prior"
RATINGS_BEFORE = "as before"
BEFORE = {"w_superstar": 1.0, "w_meh": 0.0}


def choose_ratings(
    scores: Sequence[Score],
    cis: Sequence[tuple[float, float]],
    prior: int,
    tol: float,
) -> int:
    """Index of the chosen rating weights: `prior` unless another config
    beats it beyond noise.

    A challenger counts only if it is feasible (coverage floor) and its CI low
    is above the prior's CI high on the objective. Among challengers the best
    wins (`pick_best`: ties within `tol` go to the higher tiebreak, then the
    earlier index). cis: (ci_low, ci_high) of the objective per config.
    """
    top = cis[prior][1]
    gated = [
        Score(s.objective, s.feasible and lo > top, s.tiebreak)
        for s, (lo, _) in zip(scores, cis, strict=True)
    ]
    pick = pick_best(gated, tol)
    return prior if pick is None else pick


def ratings_configs(
    tp: TuneParams, prior: Mapping[str, float]
) -> list[dict[str, float]]:
    """The grid (w_superstar outer, w_meh inner), plus the owner prior and
    "as before" (1, 0) when the grid lacks them."""
    configs = [
        {"w_superstar": a, "w_meh": b} for a, b in product(tp.w_superstar, tp.w_meh)
    ]
    for extra in (dict(prior), dict(BEFORE)):
        if extra not in configs:
            configs.append(extra)
    return configs


def tune_ratings(
    ctx: DeckContext, chosen_discovery: Mapping[str, Any]
) -> dict[str, Any]:
    """Grid over the Superstar and Meh profile weights on top of the tuned
    discovery weights (ranking mode, tune half; the profile only feeds
    discovery). Same objective and coverage floor as `tune_discovery`; the
    owner prior in params.yaml stays unless a config beats it beyond noise."""
    tp = ctx.tune_params
    profile = ctx.deck_cfg["profile"]
    prior = {
        "w_superstar": float(profile["w_superstar"]),
        "w_meh": float(profile["w_meh"]),
    }
    base = _disc_cfg(ctx, chosen_discovery)

    def evaluate(cfg: Mapping[str, Any]) -> dict[str, Any]:
        policy = build_policy("discovery", ctx, _with(base, profile=cfg))
        out: dict[str, Any] = run(ctx, {"discovery": policy}, ctx.tune, ("ranking",))[
            "discovery"
        ]
        return out

    def to_score(entry: dict[str, Any]) -> Score:
        m = key_metrics(entry)
        cov = m["coverage_ranking"]
        return Score(
            m["recall_at_k"],
            not math.isnan(cov) and cov >= tp.min_coverage,
            m["tail_recall_at_k"],
        )

    search = Searcher("ratings", evaluate, to_score)
    search.stage = "grid"
    configs = ratings_configs(tp, prior)
    scores = [search(c) for c in configs]
    entries = [search.entry(c) for c in configs]
    stats = [e["ranking"]["recall_at_k"] for e in entries]
    cis = [(_num(st.get("ci_low")), _num(st.get("ci_high"))) for st in stats]
    i_prior = configs.index(prior)
    pick = choose_ratings(scores, cis, i_prior, DISCOVERY_TOL)
    rows = []
    for i, (c, e) in enumerate(zip(configs, entries, strict=True)):
        m = key_metrics(e)
        role = ""
        if i == i_prior:
            role = RATINGS_PRIOR
        elif c == BEFORE:
            role = RATINGS_BEFORE
        rows.append(
            {
                **c,
                "role": role,
                "recall_at_k": dict(stats[i]),
                "hit_rate_at_k": m["hit_rate_at_k"],
                "tail_recall_at_k": m["tail_recall_at_k"],
                "coverage_ranking": m["coverage_ranking"],
                "feasible": scores[i].feasible,
                "beats_prior": i != i_prior
                and scores[i].feasible
                and cis[i][0] > cis[i_prior][1],
            }
        )
    return {
        "prior": prior,
        "min_coverage": tp.min_coverage,
        "superstar_threshold": tp.superstar_threshold,
        "chosen": configs[pick],
        "chosen_is_prior": pick == i_prior,
        "rows": rows,
        "n_configs": len(configs),
    }


# ---- tables ----------------------------------------------------------------


def _f(x: Any, digits: int = 3) -> str:
    v = _num(x)
    return "n/a" if math.isnan(v) else f"{v:.{digits}f}"


def _stat(stat: Mapping[str, Any] | None, digits: int) -> str:
    if not stat or stat.get("mean") is None or math.isnan(_num(stat["mean"])):
        return "n/a"
    return (
        f"{_f(stat['mean'], digits)} "
        f"[{_f(stat.get('ci_low'), digits)}, {_f(stat.get('ci_high'), digits)}]"
    )


def _md(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]
    return "\n".join(lines)


def _yn(flag: bool) -> str:
    return "yes" if flag else "no"


def tuning_note(meta: Mapping[str, Any]) -> str:
    return (
        f"Tune half only: n = {meta['n_users_tune']} users of {meta['n_users_sampled']} "
        f"sampled, {meta['variant']}, {meta['rounds']} session rounds, seed {meta['seed']}. "
        f"{NOTE_LICENCE}"
    )


def _is_chosen(config: Mapping[str, Any], chosen: Mapping[str, Any]) -> bool:
    return all(config[k] == chosen[k] for k in chosen)


def history_tuning_table(res: Mapping[str, Any], k: int) -> str:
    rows = []
    for i, t in enumerate(res["trials"], start=1):
        c, m = t["config"], t["metrics"]
        rows.append(
            [
                str(i),
                t["stage"],
                *(_f(c[x], 3) for x in HISTORY_COORDS),
                _f(t["objective"], 2),
                _f(m["coverage_session"], 3),
                _f(m["tail_recall_at_k"], 4),
                _f(m["recall_at_k"], 4),
                _yn(t["feasible"]),
                "chosen" if _is_chosen(c, res["chosen"]) else "",
            ]
        )
    head = [
        "#",
        "stage",
        *HISTORY_COORDS,
        "history_yield (session)",
        "coverage (session)",
        f"tail_recall@{k} (ranking)",
        f"recall@{k} (ranking)",
        "feasible",
        "",
    ]
    return _md(head, rows)


def discovery_tuning_table(res: Mapping[str, Any], k: int) -> str:
    rows = []
    for i, t in enumerate(res["trials"], start=1):
        c, m = t["config"], t["metrics"]
        rows.append(
            [
                str(i),
                t["stage"],
                _f(c["w_pop"], 3),
                _f(c["alpha"], 3),
                str(int(c["max_k"])),
                str(int(c["likes_per_interest"])),
                _f(t["objective"], 4),
                _f(m["hit_rate_at_k"], 3),
                _f(m["tail_recall_at_k"], 4),
                _f(m["coverage_ranking"], 3),
                _yn(t["feasible"]),
                "chosen" if _is_chosen(c, res["chosen"]) else "",
            ]
        )
    head = [
        "#",
        "stage",
        "w_pop",
        "alpha",
        "max_k",
        "likes_per_interest",
        f"recall@{k}",
        f"hit_rate@{k}",
        f"tail_recall@{k}",
        "coverage (ranking)",
        "feasible",
        "",
    ]
    return _md(head, rows)


def niche_tuning_table(res: Mapping[str, Any], k: int) -> str:
    rows = []
    for row in [res["off"], *res["rows"]]:
        is_off = row["beta"] is None
        rows.append(
            [
                "off" if is_off else _f(row["beta"], 2),
                _f(row["mainstream_recall"], 4),
                _f(row["niche_recall"], 4),
                _f(row["niche_tail_recall"], 4),
                _f(row["coverage_ranking"], 3),
                "reference" if is_off else _yn(row["feasible"]),
                "chosen" if not is_off and row["beta"] == res["chosen_beta"] else "",
            ]
        )
    head = [
        "beta",
        f"mainstream recall@{k}",
        f"niche recall@{k}",
        f"niche tail_recall@{k}",
        "coverage (ranking)",
        "feasible",
        "",
    ]
    return _md(head, rows)


def ratings_tuning_table(res: Mapping[str, Any], k: int) -> str:
    rows = []
    for r in res["rows"]:
        rows.append(
            [
                _f(r["w_superstar"], 2),
                _f(r["w_meh"], 2),
                r["role"],
                _stat(r["recall_at_k"], 4),
                _f(r["hit_rate_at_k"], 3),
                _f(r["tail_recall_at_k"], 4),
                _f(r["coverage_ranking"], 3),
                _yn(r["feasible"]),
                "reference" if r["role"] == RATINGS_PRIOR else _yn(r["beats_prior"]),
                "chosen" if _is_chosen(r, res["chosen"]) else "",
            ]
        )
    head = [
        "w_superstar",
        "w_meh",
        "",
        f"recall@{k} [95% CI]",
        f"hit_rate@{k}",
        f"tail_recall@{k}",
        "coverage (ranking)",
        "feasible",
        "beats prior",
        "",
    ]
    return _md(head, rows)


def ratings_block(result: Mapping[str, Any], k: int) -> str:
    """Body of the TUNING:E007 block."""
    note = tuning_note(result["meta"])
    r = result["ratings"]
    star = r["superstar_threshold"]
    labels = (
        f"a pre-cutoff MovieLens rating >= {star:g} is labelled Superstar"
        if star is not None
        else "no Superstar labels (deck_tune.superstar_threshold is null)"
    )
    kept = "kept" if r["chosen_is_prior"] else "replaced"
    return (
        f"Discovery source on the tuned discovery weights "
        f"({_fmt_cfg(result['discovery']['chosen'])}), ranking mode; {labels}; "
        f"Meh = ratings of 3 to 3.5 stars (already seen_neutral). Objective: ranking "
        f"recall@{k}. The owner prior ({_fmt_cfg(r['prior'])}) is kept unless another "
        f"config is feasible (coverage (ranking) >= {r['min_coverage']:g}) and its "
        f"recall@{k} CI low is above the prior's CI high; among such configs the best "
        f"wins (ties within {DISCOVERY_TOL:g} go to the higher tail_recall@{k}, then "
        f"the earlier row).\n\n"
        + ratings_tuning_table(r, k)
        + f"\n\nChosen: {_fmt_cfg(r['chosen'])} (owner prior {kept}; "
        f"{r['n_configs']} configs tried).\n\n" + note
    )


def tuning_blocks(result: Mapping[str, Any], k: int) -> dict[str, str]:
    """Body of the TUNING:E004 and TUNING:E005 blocks."""
    note = tuning_note(result["meta"])
    base = result["baselines"]
    pop, knn = base["popularity"], base["knn-tfidf"]
    h, d, n = result["history"], result["discovery"], result["niche"]
    h_text = (
        f"Reference (tune half): popularity session history_yield "
        f"{_stat(pop['session'].get('history_yield'), 1)}, session coverage "
        f"{_f(pop['coverage_session'])}; coverage floor = {h['min_coverage_ratio']:g} x "
        f"{_f(h['popularity_coverage_session'])} = {_f(h['coverage_floor'])}. "
        f"Objective: session history_yield; ties within {HISTORY_TOL:g} go to the "
        f"higher ranking tail_recall@{k}, then the earlier grid value.\n\n"
        + history_tuning_table(h, k)
        + f"\n\nChosen: {_fmt_cfg(h['chosen'])} "
        f"(feasible: {_yn(h['chosen_feasible'])}; {h['n_configs']} configs tried).\n\n"
        + note
    )
    d_text = (
        f"Reference (tune half): knn-tfidf ranking recall@{k} "
        f"{_stat(knn['ranking'].get('recall_at_k'), 3)}, coverage (ranking) "
        f"{_f(knn['coverage_ranking'])}. Objective: ranking recall@{k}; feasible only "
        f"with coverage (ranking) >= {d['min_coverage']:g}; ties within "
        f"{DISCOVERY_TOL:g} go to the higher tail_recall@{k}, then the lower w_pop.\n\n"
        + discovery_tuning_table(d, k)
        + f"\n\nChosen: {_fmt_cfg(d['chosen'])} "
        + (
            f"(feasible: {_yn(d['chosen_feasible'])}; {d['n_configs']} configs tried)."
            if d["grid_feasible"]
            else "(no feasible config on the grid; the params.yaml values are kept)."
        )
        + "\n\nNiche-aware variant on top of the chosen weights (cohort numbers, "
        f"ranking mode). A beta is feasible when its mainstream-cohort recall@{k} is "
        f"at least the CI low of the niche-off mainstream recall "
        f"({_f(n['mainstream_recall_floor'], 4)}).\n\n"
        + niche_tuning_table(n, k)
        + f"\n\nChosen beta: {_chosen_beta(n)}.\n\n"
        + note
    )
    return {"TUNING:E004": h_text, "TUNING:E005": d_text}


def _fmt_cfg(cfg: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} = {v:g}" for k, v in cfg.items())


def _chosen_beta(n: Mapping[str, Any]) -> str:
    if n["chosen_beta"] is None:
        return f"none ({n['note']})"
    flag = "improves" if n["improves_niche_tail"] else "does not improve"
    return f"{n['chosen_beta']:g} ({flag} the niche-off niche-cohort tail recall)"


def yaml_snippet(result: Mapping[str, Any]) -> str:
    """The chosen values as YAML to paste into params.yaml (never written)."""
    h, d, n = result["history"], result["discovery"], result["niche"]
    chosen = d["chosen"]
    deck: dict[str, Any] = {
        "history": {c: float(h["chosen"][c]) for c in HISTORY_COORDS},
        "discovery": {
            "alpha": float(chosen["alpha"]),
            "w_pop": float(chosen["w_pop"]),
        },
        "profile": {
            "max_k": int(chosen["max_k"]),
            "likes_per_interest": int(chosen["likes_per_interest"]),
        },
        "niche": {"beta": n["chosen_beta"]},
    }
    if "ratings" in result:
        c = result["ratings"]["chosen"]
        deck["profile"].update(
            w_superstar=float(c["w_superstar"]), w_meh=float(c["w_meh"])
        )
    text = yaml.safe_dump({"deck": deck}, sort_keys=False)
    if n["chosen_beta"] is None:
        text += "# niche: no feasible beta; keep deck.niche.enabled: false\n"
    return str(text)


# ---- commands --------------------------------------------------------------


def write_blocks(docs_dir: Path, fname: str, blocks: Mapping[str, str]) -> None:
    """Replace the given marker blocks of one record; text outside is kept."""
    path = docs_dir / fname
    text = path.read_text(encoding="utf-8")
    for marker, body in blocks.items():
        text = replace_block(text, marker, body)
    path.write_text(text, encoding="utf-8")


def common_meta(
    ctx: DeckContext, split: str, users: Sequence[SimUser]
) -> dict[str, Any]:
    p = ctx.params
    return {
        "variant": p.variant,
        "licence": LICENCE,
        "note": NOTE_LICENCE,
        "catalog_version": ctx.manifest.get("catalog_version"),
        "feature_version": ctx.manifest.get("feature_version"),
        "params_hash": ctx.manifest.get("params_hash"),
        "n_catalog": ctx.n_catalog,
        "n_users_available": ctx.n_usable,
        "n_users_sampled": len(ctx.users),
        "n_users_tune": len(ctx.tune),
        "n_users_report": len(ctx.report),
        "n_users_evaluated": len(users),
        "split": split,
        "rounds": p.deck_rounds,
        "seed": p.seed,
        "k": p.k,
        "n_boot": p.n_boot,
        "tail_pct": p.tail_pct,
        "batch_size": p.batch_size,
        "jobs": ctx.jobs,
        "cohort_thresholds": {"low": ctx.thresholds[0], "high": ctx.thresholds[1]},
        "drops": ctx.drops,
        "deck": ctx.deck_cfg,
        "deck_tune": {
            "history": {c: list(v) for c, v in ctx.tune_params.history.items()},
            "min_coverage_ratio": ctx.tune_params.min_coverage_ratio,
            "w_pop": list(ctx.tune_params.w_pop),
            "alpha": list(ctx.tune_params.alpha),
            "min_coverage": ctx.tune_params.min_coverage,
            "beta": list(ctx.tune_params.beta),
            "low_w_pop": ctx.tune_params.low_w_pop,
            "extra_round": ctx.tune_params.extra_round,
            "superstar_threshold": ctx.tune_params.superstar_threshold,
            "w_superstar": list(ctx.tune_params.w_superstar),
            "w_meh": list(ctx.tune_params.w_meh),
        },
        "git_commit": git_commit(),
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_nan(payload), indent=2) + "\n", encoding="utf-8")


def tune(ctx: DeckContext, out: Path, docs_dir: Path) -> dict[str, Any]:
    """Tune on the tune half only; write the JSON and the TUNING blocks."""
    started = time.perf_counter()
    users = ctx.tune
    if not users:
        raise ValueError("the tune half has no users")
    logger.info(
        "tune: %d users (report half of %d is not touched)", len(users), len(ctx.report)
    )
    base_policies = {n: build_policy(n, ctx, ctx.deck_cfg) for n in BASELINES}
    baselines = run(ctx, base_policies, users, MODES)
    history, _ = tune_history(ctx, baselines)
    discovery, _ = tune_discovery(ctx)
    ratings = tune_ratings(ctx, discovery["chosen"])
    niche = tune_niche(ctx, discovery["chosen"], ratings["chosen"])
    meta = common_meta(ctx, "tune", users)
    result: dict[str, Any] = {
        "meta": meta,
        "baselines": baselines,
        "history": history,
        "discovery": discovery,
        "ratings": ratings,
        "niche": niche,
    }
    result["yaml"] = yaml_snippet(result)
    meta["run_seconds"] = round(time.perf_counter() - started, 2)
    clean = clean_nan(result)
    write_json(out, result)
    blocks = tuning_blocks(clean, ctx.params.k)
    write_blocks(docs_dir, "E004_history.md", {"TUNING:E004": blocks["TUNING:E004"]})
    write_blocks(docs_dir, "E005_discovery.md", {"TUNING:E005": blocks["TUNING:E005"]})
    write_blocks(
        docs_dir, "E007_ratings.md", {"TUNING:E007": ratings_block(clean, ctx.params.k)}
    )
    logger.info("wrote %s in %.1fs", out, meta["run_seconds"])
    return result


def report_note(meta: Mapping[str, Any]) -> str:
    return (
        f"Report half only: n = {meta['n_users_evaluated']} users of "
        f"{meta['n_users_sampled']} sampled, {meta['variant']}, {meta['rounds']} "
        f"session rounds, seed {meta['seed']}, {NOTE_LICENCE}"
    )


def source_table(summary: Mapping[str, Any], names: Sequence[str]) -> str:
    """Per-source yields of the session mode: one row per policy and source."""
    rows = []
    for name in names:
        s = summary[name]["session"]
        sources = sorted(k[len("share:") :] for k in s if k.startswith("share:"))
        for src in sources:
            rows.append(
                [
                    name,
                    src,
                    _stat(s.get(f"share:{src}"), 2),
                    _stat(s.get(f"history_yield:{src}"), 1),
                    _stat(s.get(f"watchlist_yield:{src}"), 1),
                ]
            )
    head = ["policy", "source", "share of cards", "history_yield", "watchlist_yield"]
    return (
        "Per-source breakdown (session; averaged over the users that saw the source):\n\n"
        + _md(head, rows)
    )


def _overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool | None:
    lo1, hi1 = _num(a.get("ci_low")), _num(a.get("ci_high"))
    lo2, hi2 = _num(b.get("ci_low")), _num(b.get("ci_high"))
    if any(math.isnan(x) for x in (lo1, hi1, lo2, hi2)):
        return None
    return lo1 <= hi2 and lo2 <= hi1


def _compare_row(
    label: str,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    digits: int,
    strict: bool = False,
) -> list[str]:
    """`a >= b` on the point estimates (`>` if strict), with CI overlap."""
    ma, mb = _num(a.get("mean")), _num(b.get("mean"))
    ok = not math.isnan(ma) and not math.isnan(mb) and (ma > mb if strict else ma >= mb)
    ov = _overlap(a, b)
    return [
        label,
        _stat(a, digits),
        (">" if strict else ">=") + f" {_stat(b, digits)}",
        "pass" if ok else "miss",
        "n/a" if ov is None else _yn(ov),
    ]


def _floor_row(label: str, value: float, target: float, text: str) -> list[str]:
    ok = not math.isnan(value) and not math.isnan(target) and value >= target
    return [label, _f(value), text, "pass" if ok else "miss", "n/a (no CI)"]


def bar_tables(
    summary: Mapping[str, Any], tp: TuneParams, k: int, note: str
) -> dict[str, str]:
    """The Phase 5 bar checks as tables (BAR:E004, BAR:E005).

    A check passes on the point estimate; the last column says whether the two
    CIs overlap, in which case the record must not claim a clear win.
    """
    pop, knn = summary["popularity"], summary["knn-tfidf"]
    hist, disc = summary["history"], summary["discovery"]
    nich = summary["discovery-niche"]
    head = ["check", "value [CI]", "target", "result", "CIs overlap?"]
    e004 = [
        _compare_row(
            "M5.2: history session history_yield vs popularity",
            hist["session"]["history_yield"],
            pop["session"]["history_yield"],
            1,
        ),
        _floor_row(
            "M5.2: history session coverage",
            _num(hist["coverage_session"]),
            tp.min_coverage_ratio * _num(pop["coverage_session"]),
            f">= {tp.min_coverage_ratio:g} x popularity's "
            f"{_f(pop['coverage_session'])}",
        ),
    ]

    def discovery_rows(tag: str, e: Mapping[str, Any]) -> list[list[str]]:
        return [
            _compare_row(
                f"M5.3: {tag} ranking recall@{k} vs knn-tfidf",
                e["ranking"]["recall_at_k"],
                knn["ranking"]["recall_at_k"],
                3,
            ),
            _compare_row(
                f"M5.3: {tag} ranking hit_rate@{k} vs knn-tfidf",
                e["ranking"]["hit_rate_at_k"],
                knn["ranking"]["hit_rate_at_k"],
                3,
            ),
            _floor_row(
                f"M5.3: {tag} ranking coverage",
                _num(e["coverage_ranking"]),
                tp.min_coverage,
                f">= {tp.min_coverage:g}",
            ),
        ]

    main_off = _cohort_stat(disc, "mainstream", "recall_at_k")
    main_on = _cohort_stat(nich, "mainstream", "recall_at_k")
    main_floor = _num(main_off.get("ci_low"))
    main_ok = (
        not math.isnan(_num(main_on.get("mean")))
        and not math.isnan(main_floor)
        and _num(main_on["mean"]) >= main_floor
    )
    overlap = _overlap(main_on, main_off)
    e005 = [
        *discovery_rows("discovery", disc),
        *discovery_rows("discovery-niche", nich),
        _compare_row(
            f"Niche variant: niche-cohort tail_recall@{k} vs discovery",
            _cohort_stat(nich, "niche", "tail_recall_at_k"),
            _cohort_stat(disc, "niche", "tail_recall_at_k"),
            3,
            strict=True,
        ),
        [
            f"Niche variant: mainstream-cohort recall@{k} vs discovery's CI low",
            _stat(main_on, 3),
            f">= {_f(main_floor)} (CI low of discovery's {_stat(main_off, 3)})",
            "pass" if main_ok else "miss",
            "n/a" if overlap is None else _yn(overlap),
        ],
    ]
    tail = (
        "A check passes on the point estimate. Where the two CIs overlap the "
        "record must not claim a clear win."
    )
    return {
        "BAR:E004": _md(head, e004) + "\n\n" + tail + "\n\n" + note,
        "BAR:E005": _md(head, e005) + "\n\n" + tail + "\n\n" + note,
    }


def _scaled(stat: Mapping[str, Any] | None, factor: float) -> dict[str, float]:
    """mean and CI bounds of `stat`, each multiplied by `factor` (NaN stays NaN)."""
    s = stat or {}
    return {key: _num(s.get(key)) * factor for key in ("mean", "ci_low", "ci_high")}


def m54_rows(
    summary: Mapping[str, Any], name: str, min_coverage: float
) -> list[list[str]]:
    """The three M5.4 checks of one deck variant, as `bar_tables` rows."""
    pop, knn, e = summary["popularity"], summary["knn-tfidf"], summary[name]
    return [
        _compare_row(
            f"M5.4: {name} session history_yield vs {HISTORY_FRACTION:g} x popularity",
            e["session"]["history_yield"],
            _scaled(pop["session"]["history_yield"], HISTORY_FRACTION),
            1,
        ),
        _compare_row(
            f"M5.4: {name} session watchlist_yield vs knn-tfidf",
            e["session"]["watchlist_yield"],
            knn["session"]["watchlist_yield"],
            1,
            strict=True,
        ),
        _floor_row(
            f"M5.4: {name} session coverage",
            _num(e["coverage_session"]),
            min_coverage,
            f">= {min_coverage:g}",
        ),
    ]


def bar_table_e006(summary: Mapping[str, Any], min_coverage: float, note: str) -> str:
    """BAR:E006: the M5.4 checks for deck-v1 and deck-fixed."""
    head = ["check", "value [CI]", "target", "result", "CIs overlap?"]
    rows = [r for name in E006_DECKS for r in m54_rows(summary, name, min_coverage)]
    tail = (
        "A check passes on the point estimate. Where the two CIs overlap the "
        f"record must not claim a clear win. The {HISTORY_FRACTION:g} x check "
        "compares against popularity's mean and CI bounds, each scaled by "
        f"{HISTORY_FRACTION:g}."
    )
    return _md(head, rows) + "\n\n" + tail + "\n\n" + note


def mix_verdict(summary: Mapping[str, Any], min_coverage: float) -> dict[str, Any]:
    """Fixed or adaptive history share (the `deck.mix.adaptive` value to use).

    The variant that passes more M5.4 checks wins. With the same number of
    passes the one with the higher session watchlist_yield wins, unless the
    two CIs overlap (or a CI is missing), in which case `adaptive` (the
    roadmap design) is kept.
    """
    passed = {
        n: sum(r[3] == "pass" for r in m54_rows(summary, n, min_coverage))
        for n in E006_DECKS
    }
    n_checks = len(m54_rows(summary, E006_DECKS[0], min_coverage))
    wl = {
        n: dict(summary[n]["session"].get("watchlist_yield") or {}) for n in E006_DECKS
    }
    v1, fx = passed["deck-v1"], passed["deck-fixed"]
    m1, mf = _num(wl["deck-v1"].get("mean")), _num(wl["deck-fixed"].get("mean"))
    overlap = _overlap(wl["deck-v1"], wl["deck-fixed"])
    both = f"Both pass {v1} of {n_checks} checks; session watchlist_yield "
    pair = f"{_f(m1, 2)} (deck-v1) vs {_f(mf, 2)} (deck-fixed)"
    if v1 != fx:
        adaptive = v1 > fx
        reason = (
            f"{'deck-v1 (adaptive)' if adaptive else 'deck-fixed'} passes more M5.4 "
            f"checks ({v1} vs {fx} of {n_checks} for deck-v1 vs deck-fixed)."
        )
    elif math.isnan(m1) or math.isnan(mf):
        adaptive = True
        reason = both + "is missing for a variant; kept adaptive."
    elif overlap is not False:
        adaptive = True
        what = "CIs overlap" if overlap else "CIs are missing"
        reason = both + f"{pair}; {what}; kept adaptive."
    else:
        adaptive = m1 >= mf
        reason = (
            both + f"{pair}; the CIs are disjoint, so the higher one "
            f"({'deck-v1 (adaptive)' if adaptive else 'deck-fixed'}) wins."
        )
    return {
        "adaptive": adaptive,
        "reason": reason,
        "checks_passed": passed,
        "n_checks": n_checks,
        "watchlist_yield": wl,
        "cis_overlap": overlap,
        "rule": (
            "more M5.4 checks passed wins; on equal passes the higher session "
            "watchlist_yield wins unless the CIs overlap, then adaptive is kept"
        ),
    }


def verdict_block(verdict: Mapping[str, Any], current: Any, note: str) -> str:
    """Body of VERDICT:E006."""
    rows = [
        [
            n,
            f"{verdict['checks_passed'][n]} of {verdict['n_checks']}",
            _stat(verdict["watchlist_yield"][n], 1),
        ]
        for n in E006_DECKS
    ]
    flag = "true" if verdict["adaptive"] else "false"
    return (
        f"Chosen `deck.mix.adaptive: {flag}` "
        f"(params.yaml currently has `deck.mix.adaptive: {str(current).lower()}`).\n\n"
        f"{verdict['reason']}\n\n"
        + _md(["variant", "M5.4 checks passed", "session watchlist_yield"], rows)
        + f"\n\nRule: {verdict['rule']}.\n\n"
        + note
    )


# ---- example decks ------------------------------------------------------------

EXAMPLE_BATCH = 20
EXAMPLE_LIKES = 20
EXAMPLE_DISLIKES = 5
EXAMPLE_TS = 4_102_444_800  # 2100-01-01: every dated film is eligible
EXAMPLE_POP_BAND = (0.3, 0.7)  # popularity percentile of the cinephile's likes
GENRE_COMEDY, GENRE_DRAMA, GENRE_HISTORY, GENRE_HORROR = 35, 18, 36, 27
GENRE_ROMANCE, GENRE_SCIFI = 10749, 878


@dataclass(frozen=True)
class ExampleUser:
    """A synthetic user built from catalog facts only (no MovieLens data)."""

    key: str
    description: str
    feedback: list[tuple[int, Action]]


def _genre_mask(items: ItemIndex, genre_id: int) -> np.ndarray:
    cols = np.flatnonzero(items.genre_ids == genre_id)
    if len(cols) == 0:
        return np.zeros(len(items.movie_ids), dtype=bool)
    return np.asarray(items.genres[:, cols[0]], dtype=bool)


def _top_rows(
    items: ItemIndex,
    mask: np.ndarray,
    n: int,
    lead: np.ndarray | None = None,
) -> np.ndarray:
    """First n rows of `mask`, ordered by `lead` (ascending, optional), then
    popularity descending, then movie_id."""
    rows = np.flatnonzero(mask)
    first = np.zeros(len(rows)) if lead is None else lead[rows]
    order = np.lexsort((items.movie_ids[rows], -items.popularity[rows], first))
    return rows[order][:n]


def example_users(items: ItemIndex, language: np.ndarray | None) -> list[ExampleUser]:
    """The three synthetic users of EXAMPLES:E006, built from the catalog only.

    language: original_language per catalog row ("" when unknown), or None
    when the catalog has no such column. Deterministic: ties in popularity go
    to the lower movie_id.

    a) a sci-fi / action fan who liked the 20 most popular Science Fiction films;
    b) a romance / comedy fan who liked the 20 most popular Romance or Comedy
       films and disliked the 5 most popular Horror films;
    c) a cinephile who liked 20 Drama or History films with a popularity
       percentile between 0.3 and 0.7, non-English original language first,
       then by popularity.
    """
    ids = items.movie_ids
    ok = items.release_ts <= EXAMPLE_TS
    pct = items.popularity_pct

    def likes(rows: np.ndarray) -> list[tuple[int, Action]]:
        return [(int(ids[r]), Action.LIKE) for r in rows]

    scifi = _genre_mask(items, GENRE_SCIFI)
    a = likes(_top_rows(items, scifi & ok, EXAMPLE_LIKES))

    horror = _top_rows(items, _genre_mask(items, GENRE_HORROR) & ok, EXAMPLE_DISLIKES)
    light = _genre_mask(items, GENRE_ROMANCE) | _genre_mask(items, GENRE_COMEDY)
    light &= ok & ~np.isin(np.arange(len(ids)), horror)
    b = likes(_top_rows(items, light, EXAMPLE_LIKES))
    b += [(int(ids[r]), Action.DISLIKE) for r in horror]

    lo, hi = EXAMPLE_POP_BAND
    serious = _genre_mask(items, GENRE_DRAMA) | _genre_mask(items, GENRE_HISTORY)
    serious &= ok & (pct >= lo) & (pct <= hi)
    lead = None
    if language is not None:
        non_english = (language != "en") & (language != "")
        lead = (~non_english).astype(np.float64)
    c = likes(_top_rows(items, serious, EXAMPLE_LIKES, lead))

    return [
        ExampleUser(
            "a",
            f"a sci-fi / action fan who liked the {EXAMPLE_LIKES} most popular "
            "Science Fiction films",
            a,
        ),
        ExampleUser(
            "b",
            f"a romance / comedy fan who liked {EXAMPLE_LIKES} popular Romance or "
            f"Comedy films and disliked {EXAMPLE_DISLIKES} horror films",
            b,
        ),
        ExampleUser(
            "c",
            f"a cinephile who liked {EXAMPLE_LIKES} Drama or History films with a "
            f"popularity percentile between {lo:g} and {hi:g}"
            + (", non-English films first" if language is not None else ""),
            c,
        ),
    ]


def catalog_labels(items: ItemIndex, curated_dir: Path) -> pd.DataFrame:
    """title, year and (when the column exists) original_language per catalog
    row, from movies.parquet; missing values are empty strings."""
    raw = pd.read_parquet(curated_dir / "movies.parquet")
    cols = ["movie_id", "title", "release_date"]
    if "original_language" in raw.columns:
        cols.append("original_language")
    m = (
        raw[cols]
        .drop_duplicates("movie_id")
        .set_index("movie_id")
        .reindex(items.movie_ids)
    )
    out = pd.DataFrame(index=range(len(items.movie_ids)))
    out["title"] = m["title"].fillna("").astype(str).to_numpy()
    out["year"] = m["release_date"].fillna("").astype(str).str[:4].to_numpy()
    if "original_language" in m.columns:
        out["language"] = m["original_language"].fillna("").astype(str).to_numpy()
    return out


def example_decks(ctx: DeckContext) -> str:
    """Body of EXAMPLES:E006: the first deck-v1 batch for each example user."""
    labels = catalog_labels(ctx.items, ctx.curated_dir)
    language = labels["language"].to_numpy() if "language" in labels else None
    policy = build_policy("deck-v1", ctx, ctx.deck_cfg)
    eligible = ctx.items.eligible_at(EXAMPLE_TS)
    parts = [
        "Film data comes from TMDB. Three synthetic users, built only from the "
        "catalog (no MovieLens data): each deck is the first deck-v1 batch of "
        f"{EXAMPLE_BATCH} for that history, with the params.yaml settings."
    ]
    for i, user in enumerate(example_users(ctx.items, language), start=1):
        state = UserState(i, eligible, list(user.feedback), ctx.params.seed)
        cards = policy.next_cards(state, EXAMPLE_BATCH)
        rows = []
        for pos, card in enumerate(cards, start=1):
            r = int(ctx.items.rows([card.movie_id])[0])
            title = str(labels["title"].iat[r]).replace("|", "\\|")
            rows.append([str(pos), title, str(labels["year"].iat[r]), card.source])
        n_like = sum(a in LIKE_ACTIONS for _, a in user.feedback)
        n_dis = sum(a is Action.DISLIKE for _, a in user.feedback)
        parts.append(
            f"**({user.key}) {user.description[:1].upper()}{user.description[1:]}** "
            f"({n_like} likes, {n_dis} dislikes)\n\n"
            + _md(["position", "title", "year", "source"], rows)
        )
    return "\n\n".join(parts)


def report(ctx: DeckContext, out: Path, docs_dir: Path) -> dict[str, Any]:
    """Evaluate every method on the report half; write JSON, METRICS, BAR, the
    E006 verdict and the example decks."""
    started = time.perf_counter()
    users = ctx.report
    if not users:
        raise ValueError("the report half has no users")
    logger.info(
        "report: %d users (tune half of %d is not used)", len(users), len(ctx.tune)
    )
    policies = {n: build_policy(n, ctx, ctx.deck_cfg) for n in REPORT_POLICIES}
    summary = run(ctx, policies, users, MODES)
    meta = common_meta(ctx, "report", users)
    k = ctx.params.k
    note = report_note(meta)
    metrics = {
        "METRICS:E004": "\n\n".join(
            [
                format_deck_table(summary, list(E004_POLICIES), k),
                source_table(summary, E004_POLICIES),
                note,
            ]
        ),
        "METRICS:E005": "\n\n".join(
            [
                format_deck_table(summary, list(E005_POLICIES), k),
                format_cohort_table(summary, list(E005_POLICIES), k),
                note,
            ]
        ),
    }
    bars = bar_tables(summary, ctx.tune_params, k, note)
    min_cov = ctx.tune_params.min_coverage
    verdict = mix_verdict(summary, min_cov)
    e006 = {
        "METRICS:E006": "\n\n".join(
            [
                format_deck_table(summary, list(E006_POLICIES), k),
                source_table(summary, E006_DECKS),
                format_cohort_table(summary, list(E006_COHORT_POLICIES), k),
                note,
            ]
        ),
        "BAR:E006": bar_table_e006(summary, min_cov, note),
        "VERDICT:E006": verdict_block(
            verdict, ctx.deck_cfg.get("mix", {}).get("adaptive"), note
        ),
        "EXAMPLES:E006": example_decks(ctx),
    }
    for fname, tag in (("E004_history.md", "E004"), ("E005_discovery.md", "E005")):
        blocks = {
            f"METRICS:{tag}": metrics[f"METRICS:{tag}"],
            f"BAR:{tag}": bars[f"BAR:{tag}"],
        }
        write_blocks(docs_dir, fname, blocks)
    write_blocks(docs_dir, "E006_mixer.md", e006)
    meta["run_seconds"] = round(time.perf_counter() - started, 2)
    write_json(out, {"meta": meta, "policies": summary, "verdict": verdict})
    logger.info("wrote %s in %.1fs", out, meta["run_seconds"])
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("tune", "report"))
    ap.add_argument("--params", type=Path, default=Path("params.yaml"))
    ap.add_argument(
        "--interactions", type=Path, default=Path("data/eval/interactions.parquet")
    )
    ap.add_argument("--curated-dir", type=Path, default=Path("data/curated"))
    ap.add_argument("--features-dir", type=Path, default=Path("data/features"))
    ap.add_argument("--docs-dir", type=Path, default=Path("docs/experiments"))
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: data/eval/deck_<tuning|metrics>.json",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="worker processes (default deck_tune.jobs)",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("apps.eval.evaluate").setLevel(logging.WARNING)
    if args.jobs is not None and args.jobs < 1:
        print("error: --jobs must be >= 1", file=sys.stderr)
        return EXIT_USAGE
    if not args.interactions.is_file():
        print(
            f"error: {args.interactions} not found. Run the movielens stage first "
            "(`pixi run eval-real`).",
            file=sys.stderr,
        )
        return EXIT_MISSING_INPUT
    out = args.out or DEFAULT_OUT[args.command]
    try:
        ctx = build_context(
            args.params,
            args.interactions,
            args.curated_dir,
            args.features_dir,
            args.jobs,
        )
        if args.command == "tune":
            result = tune(ctx, out, args.docs_dir)
            print(result["yaml"])
        else:
            report(ctx, out, args.docs_dir)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE if isinstance(exc, ValueError) else EXIT_MISSING_INPUT
    return 0


if __name__ == "__main__":
    sys.exit(main())
