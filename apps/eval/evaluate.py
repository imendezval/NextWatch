"""Real-data evaluation of every policy on MovieLens users (milestone M2.R).

Reads the interactions written by `apps.eval.movielens`, splits each sampled
user at a per-user cutoff, and runs every policy through the simulator in both
modes: a cold-start swipe session and a top-k ranking against the films the
user rated after the cutoff. Results go to `data/eval/metrics.json` and to the
METRICS blocks of the experiment records E000 to E003.

Everything derived here comes from MovieLens (research use only); MovieLens
files are never committed.

Run: python -m apps.eval.evaluate   (reads params.yaml)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml  # type: ignore[import-untyped]

from apps.eval.metrics import (
    NAN,
    aggregate,
    coverage,
    ranking_metrics,
    session_metrics,
)
from apps.eval.seed_lists import replace_block
from apps.eval.simulator import (
    SimParams,
    SimUser,
    rank_for_user,
    relevant_for_ranking,
    run_session,
    split_user,
)
from apps.features.io import (
    ItemVectors,
    load_item_vectors,
    normalized_rows,
)
from apps.features.io import replace_block as replace_vector_block
from apps.recsys.baselines import (
    GenrePolicy,
    GenreWeights,
    PopularityPolicy,
    RandomPolicy,
)
from apps.recsys.diversified import DiversifiedKnnPolicy, load_clusters
from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy, KnnWeights
from apps.recsys.policy import Policy

logger = logging.getLogger(__name__)

LICENCE = "derived from MovieLens (research use only)"
POLICY_NAMES = (
    "random",
    "popularity",
    "genre",
    "knn-tfidf",
    "knn-embeddings",
    "knn-diverse",
)
PROGRESS_EVERY = 100
EXIT_MISSING_INPUT = 2

# (doc file, marker, policies in the table). A table is written only when every
# one of its policies was run; E000 lists all policies that were run.
DOC_TABLES: tuple[tuple[str, str, tuple[str, ...] | None], ...] = (
    ("E000_baselines.md", "METRICS:E000", None),
    ("E001_knn.md", "METRICS:E001", ("random", "popularity", "genre", "knn-tfidf")),
    ("E002_clustering.md", "METRICS:E002", ("knn-tfidf", "knn-diverse")),
    ("E003_text.md", "METRICS:E003", ("knn-tfidf", "knn-embeddings")),
)


@dataclass(frozen=True)
class EvalParams:
    """The `eval` section of params.yaml."""

    n_users: int = 2000
    seed: int = 42
    cutoff_quantile: float = 0.8
    min_ratings: int = 20
    like_threshold: float = 4.0
    dislike_threshold: float = 2.5
    batch_size: int = 20
    n_rounds: int = 5
    k: int = 20
    n_boot: int = 1000
    variant: str = "ml-latest-small"
    policies: tuple[str, ...] = POLICY_NAMES

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> EvalParams:
        known = {f for f in cls.__dataclass_fields__}
        raw = {k: v for k, v in cfg.items() if k in known}
        if "policies" in raw:
            raw["policies"] = tuple(raw["policies"])
        params = cls(**raw)
        unknown = [p for p in params.policies if p not in POLICY_NAMES]
        if unknown:
            raise ValueError(f"unknown policies {unknown}; known: {list(POLICY_NAMES)}")
        if len(set(params.policies)) != len(params.policies):
            raise ValueError("eval.policies has duplicates")
        if params.n_users < 1 or params.k < 1 or params.batch_size < 1:
            raise ValueError("eval.n_users, k and batch_size must be >= 1")
        return params

    @property
    def sim(self) -> SimParams:
        return SimParams(
            like_threshold=self.like_threshold,
            dislike_threshold=self.dislike_threshold,
            cutoff_quantile=self.cutoff_quantile,
        )


# ---- users -----------------------------------------------------------------


def _has_relevant(user: SimUser, items: ItemIndex) -> bool:
    """True if some post-cutoff film is eligible at the cutoff.

    Same test as `relevant_for_ranking(user, items.eligible_at(cutoff))` but
    without materialising the eligible set, so scanning 100k users stays cheap.
    """
    if not user.post:
        return False
    rows = items.rows(sorted(user.post))
    return bool((items.release_ts[rows] <= user.cutoff_ts).any())


def prepare_users(
    interactions: pd.DataFrame, items: ItemIndex, params: EvalParams
) -> tuple[list[SimUser], dict[str, int]]:
    """Split every user and drop the unusable ones, counting each reason.

    Returns users sorted by user_id and the drop counts. Reasons, checked in
    this order: fewer than min_ratings interactions on catalog films, no
    pre-cutoff film, no post-cutoff film that is eligible at the cutoff.
    """
    df = interactions[["user_id", "movie_id", "rating", "timestamp"]]
    n_all = len(df)
    df = df[df["movie_id"].isin(items.movie_ids)]
    drops = {
        "interactions_outside_catalog": n_all - len(df),
        "users_total": int(df["user_id"].nunique()),
        "fewer_than_min_ratings": 0,
        "no_history": 0,
        "no_relevant_films": 0,
    }
    df = df.sort_values(["user_id", "timestamp", "movie_id"], kind="stable")
    uid = df["user_id"].to_numpy(dtype=np.int64)
    bounds = np.flatnonzero(np.diff(uid)) + 1
    starts = np.concatenate([[0], bounds]) if len(uid) else np.empty(0, dtype=np.int64)
    stops = np.concatenate([bounds, [len(uid)]]) if len(uid) else starts
    users: list[SimUser] = []
    sim = params.sim
    for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
        if b - a < params.min_ratings:
            drops["fewer_than_min_ratings"] += 1
            continue
        user = split_user(int(uid[a]), df.iloc[a:b], sim)
        if not user.pre:
            drops["no_history"] += 1
        elif not _has_relevant(user, items):
            drops["no_relevant_films"] += 1
        else:
            users.append(user)
    return users, drops


def sample_users(users: Sequence[SimUser], n_users: int, seed: int) -> list[SimUser]:
    """Seeded sample without replacement, taken from users sorted by user_id."""
    ordered = sorted(users, key=lambda u: u.user_id)
    n = min(n_users, len(ordered))
    if n == len(ordered):
        return ordered
    pick = np.sort(np.random.default_rng(seed).choice(len(ordered), n, replace=False))
    return [ordered[i] for i in pick.tolist()]


# ---- policies --------------------------------------------------------------


def build_policies(
    names: Sequence[str],
    items: ItemIndex,
    vectors: ItemVectors,
    embeddings: np.ndarray | None,
    clusters: np.ndarray | None,
    recsys_cfg: Mapping[str, Any],
    text_source: str = "tfidf",
) -> dict[str, Policy]:
    """Each requested policy, built once, in the order of `names`."""
    if text_source not in ("tfidf", "embeddings"):
        raise ValueError(
            f"recsys.text_source must be tfidf or embeddings, got {text_source!r}"
        )
    knn_weights = KnnWeights(**recsys_cfg.get("knn", {}))
    genre_weights = GenreWeights(**recsys_cfg.get("genre", {}))
    div_cfg = recsys_cfg.get("diversify", {})

    knns: dict[str, KnnPolicy] = {}

    def knn(kind: str) -> KnnPolicy:
        if kind not in knns:
            if kind == "tfidf":
                knns[kind] = KnnPolicy(items, vectors, knn_weights, "knn-tfidf")
            else:
                if embeddings is None:
                    raise ValueError("text embeddings are required but not loaded")
                swapped = replace_vector_block(vectors, "text", embeddings)
                knns[kind] = KnnPolicy(items, swapped, knn_weights, "knn-embeddings")
        return knns[kind]

    out: dict[str, Policy] = {}
    for name in names:
        if name == "random":
            out[name] = RandomPolicy(items)
        elif name == "popularity":
            out[name] = PopularityPolicy(items)
        elif name == "genre":
            out[name] = GenrePolicy(items, genre_weights)
        elif name == "knn-tfidf":
            out[name] = knn("tfidf")
        elif name == "knn-embeddings":
            out[name] = knn("embeddings")
        elif name == "knn-diverse":
            if clusters is None:
                raise ValueError("cluster labels are required but not loaded")
            out[name] = DiversifiedKnnPolicy(
                knn(text_source),
                clusters,
                pool_factor=int(div_cfg.get("pool_factor", 5)),
                max_per_cluster=int(div_cfg.get("max_per_cluster", 3)),
            )
        else:
            raise ValueError(f"unknown policy {name!r}")
    return out


# ---- running ---------------------------------------------------------------


@dataclass
class PolicyResult:
    session: list[dict[str, float]]
    ranking: list[dict[str, float]]
    session_lists: list[list[int]]
    ranking_lists: list[list[int]]


def evaluate_users(
    policies: Mapping[str, Policy],
    users: Sequence[SimUser],
    items: ItemIndex,
    ild_vectors: Any,
    params: EvalParams,
) -> dict[str, PolicyResult]:
    """Run every policy for every user: same users, eligible set, K, rounds, seed.

    The eligible set of a user is `items.eligible_at(user.cutoff_ts)`; the
    session is cold start and the ranking sees only the pre-cutoff history.
    ILD is measured in the same vector space for every policy.
    """
    results = {name: PolicyResult([], [], [], []) for name in policies}
    started = time.perf_counter()
    for i, user in enumerate(users, start=1):
        eligible = items.eligible_at(user.cutoff_ts)
        relevant = relevant_for_ranking(user, eligible)
        for name, policy in policies.items():
            res = results[name]
            cards = run_session(
                policy, user, eligible, params.batch_size, params.n_rounds, params.seed
            )
            res.session.append(session_metrics(cards, items, ild_vectors))
            res.session_lists.append([c.movie_id for c in cards])
            ranked = rank_for_user(policy, user, eligible, params.k, params.seed)
            res.ranking.append(
                ranking_metrics(ranked, relevant, params.k, items, ild_vectors)
            )
            res.ranking_lists.append(ranked)
        if i % PROGRESS_EVERY == 0 or i == len(users):
            logger.info(
                "evaluated %d / %d users (%.1fs)",
                i,
                len(users),
                time.perf_counter() - started,
            )
    return results


def summarize(
    results: Mapping[str, PolicyResult], n_catalog: int, params: EvalParams
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, res in results.items():
        out[name] = {
            "n_users": len(res.session),
            "session": aggregate(res.session, params.n_boot, params.seed),
            "ranking": aggregate(res.ranking, params.n_boot, params.seed),
            "coverage_session": coverage(res.session_lists, n_catalog),
            "coverage_ranking": coverage(res.ranking_lists, n_catalog),
        }
    return out


# ---- output ----------------------------------------------------------------


def clean_nan(obj: Any) -> Any:
    """NaN -> None, recursively, so the JSON is strictly valid."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean_nan(v) for v in obj]
    return obj


def _num(x: Any) -> float:
    return NAN if x is None else float(x)


def _cell(stat: Mapping[str, Any], digits: int) -> str:
    mean, lo, hi = _num(stat["mean"]), _num(stat["ci_low"]), _num(stat["ci_high"])
    if math.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def format_table(summary: Mapping[str, Any], names: Sequence[str], k: int) -> str:
    """Markdown table; cells `mean [low, high]` (coverage: point value only)."""
    head = (
        "| policy | history_yield | label_yield | watchlist_yield "
        f"| recall@{k} | ndcg@{k} | ild | pop_pct | coverage |"
    )
    rows = [head, "|---|" + "---|" * 8]
    for name in names:
        p = summary[name]
        s, r = p["session"], p["ranking"]
        cov = _num(p["coverage_session"])
        cells = [
            _cell(s["history_yield"], 1),
            _cell(s["label_yield"], 1),
            _cell(s["watchlist_yield"], 1),
            _cell(r["recall_at_k"], 3),
            _cell(r["ndcg_at_k"], 3),
            _cell(s["ild"], 3),
            _cell(s["pop_pct"], 3),
            "n/a" if math.isnan(cov) else f"{cov:.3f}",
        ]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_note(n_users: int, variant: str, seed: int) -> str:
    return (
        f"n = {n_users} users, {variant}, seed {seed}, {LICENCE}. "
        "Ranking-mode ild/pop_pct and hit rate are in data/eval/metrics.json."
    )


def fill_docs(
    docs_dir: Path, summary: Mapping[str, Any], params: EvalParams, n_users: int
) -> list[str]:
    """Replace the METRICS blocks of E000 to E003; returns the files written."""
    ran = list(summary)
    written: list[str] = []
    for fname, marker, names in DOC_TABLES:
        wanted = list(names) if names is not None else ran
        if not all(n in summary for n in wanted):
            logger.warning("skipping %s: not every policy %s was run", fname, wanted)
            continue
        path = docs_dir / fname
        body = (
            format_table(summary, wanted, params.k)
            + "\n\n"
            + table_note(n_users, params.variant, params.seed)
        )
        path.write_text(
            replace_block(path.read_text(encoding="utf-8"), marker, body),
            encoding="utf-8",
        )
        written.append(fname)
    return written


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def load_embeddings(path: Path, items: ItemIndex) -> np.ndarray:
    with np.load(path) as z:
        movie_ids = z["movie_ids"].astype(np.int64)
        E = np.asarray(z["E"], dtype=np.float32)
    if not np.array_equal(movie_ids, items.movie_ids):
        raise ValueError(f"{path} movie_ids are not aligned with the catalog")
    return E


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", type=Path, default=Path("params.yaml"))
    ap.add_argument(
        "--interactions", type=Path, default=Path("data/eval/interactions.parquet")
    )
    ap.add_argument("--curated-dir", type=Path, default=Path("data/curated"))
    ap.add_argument("--features-dir", type=Path, default=Path("data/features"))
    ap.add_argument("--out", type=Path, default=Path("data/eval/metrics.json"))
    ap.add_argument("--docs-dir", type=Path, default=Path("docs/experiments"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = time.perf_counter()

    if not args.interactions.is_file():
        print(
            f"error: {args.interactions} not found. Run the movielens stage first "
            "(`pixi run eval-real`).",
            file=sys.stderr,
        )
        return EXIT_MISSING_INPUT
    cfg = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    params = EvalParams.from_cfg(cfg["eval"])
    features_cfg = cfg["features"]
    recsys_cfg = cfg.get("recsys", {})
    text_source = str(recsys_cfg.get("text_source", "tfidf"))
    cur, feat = args.curated_dir, args.features_dir

    items = ItemIndex.from_paths(
        cur / "catalog.parquet", cur / "movies.parquet", cur / "movie_genres.parquet"
    )
    manifest = json.loads((feat / "manifest.json").read_text(encoding="utf-8"))
    vectors = load_item_vectors(
        feat / "item_vectors.npz", feat / "manifest.json", features_cfg["weights"]
    )
    needs_emb = "knn-embeddings" in params.policies or (
        "knn-diverse" in params.policies and text_source == "embeddings"
    )
    embeddings = (
        load_embeddings(feat / "text_embeddings.npz", items) if needs_emb else None
    )
    clusters = (
        load_clusters(feat / "clusters.parquet", items)
        if "knn-diverse" in params.policies
        else None
    )
    policies = build_policies(
        params.policies, items, vectors, embeddings, clusters, recsys_cfg, text_source
    )
    # One shared space for ILD, so no policy is measured in its own geometry.
    ild_vectors = normalized_rows(vectors.X)

    interactions = pd.read_parquet(args.interactions)
    usable, drops = prepare_users(interactions, items, params)
    sampled = sample_users(usable, params.n_users, params.seed)
    logger.info(
        "users: %d total, %d usable, %d sampled; drops %s",
        drops["users_total"],
        len(usable),
        len(sampled),
        {k: v for k, v in drops.items() if k != "users_total"},
    )
    if not sampled:
        print("error: no usable users after filtering", file=sys.stderr)
        return EXIT_MISSING_INPUT

    results = evaluate_users(policies, sampled, items, ild_vectors, params)
    summary = summarize(results, len(items.movie_ids), params)

    meta = {
        "variant": params.variant,
        "licence": LICENCE,
        "catalog_version": manifest.get("catalog_version"),
        "feature_version": manifest.get("feature_version"),
        "params_hash": manifest.get("params_hash"),
        "text_source": text_source,
        "n_catalog": int(len(items.movie_ids)),
        "n_users_sampled": len(sampled),
        "n_users_available": len(usable),
        "drops": drops,
        "eval": {
            "n_users": params.n_users,
            "seed": params.seed,
            "cutoff_quantile": params.cutoff_quantile,
            "min_ratings": params.min_ratings,
            "like_threshold": params.like_threshold,
            "dislike_threshold": params.dislike_threshold,
            "batch_size": params.batch_size,
            "n_rounds": params.n_rounds,
            "k": params.k,
            "n_boot": params.n_boot,
            "policies": list(params.policies),
        },
        "git_commit": git_commit(),
        "run_seconds": 0.0,
    }
    written = fill_docs(args.docs_dir, summary, params, len(sampled))
    meta["run_seconds"] = round(time.perf_counter() - started, 2)
    payload = clean_nan({"meta": meta, "policies": summary})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "wrote %s and %s in %.1fs", args.out, ", ".join(written), meta["run_seconds"]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
