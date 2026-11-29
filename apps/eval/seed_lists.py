"""Item-only check of the cluster-diversified deck (M3.5), on seed films.

No users: each seed film is a single LIKE, and the lists of plain kNN and of
the cluster-diversified policy are compared on diversity, coverage and a
relevance proxy (cosine similarity to the seed film). The harness comparison
on MovieLens users (recall, history yield) is a separate step (M2.R).

Run: python -m apps.eval.seed_lists
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

from apps.eval.metrics import bootstrap_ci, intra_list_diversity
from apps.features.io import load_item_vectors
from apps.recsys.diversified import DiversifiedKnnPolicy, load_clusters
from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy
from apps.recsys.policy import Action, Policy, UserState

MARKER = "SEEDLISTS:E002"
# (key, table header); coverage is population-level, the rest are per list.
COLUMNS = (
    ("ild", "ILD"),
    ("coverage", "coverage"),
    ("seed_sim", "sim to seed"),
    ("n_clusters", "clusters per list"),
    ("pop_pct", "pop_pct"),
)


def make_lists(
    policy: Policy, items: ItemIndex, seed_ids: Sequence[int], n: int
) -> list[list[int]]:
    """One list of n movie_ids per seed film (a single LIKE, all else eligible)."""
    out: list[list[int]] = []
    for sid in seed_ids:
        state = UserState(
            user_id=0, eligible=items.movie_ids, feedback=[(int(sid), Action.LIKE)]
        )
        out.append([c.movie_id for c in policy.next_cards(state, n)])
    return out


def per_list_metrics(
    lists: Sequence[Sequence[int]],
    seed_ids: Sequence[int],
    items: ItemIndex,
    Xn: Any,
    clusters: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-list arrays (one entry per seed film): ild, seed_sim, n_clusters, pop_pct."""
    nan = float("nan")
    ild, sim, ncl, pop = [], [], [], []
    for sid, ids in zip(seed_ids, lists, strict=True):
        rows = items.rows(list(ids))
        ild.append(intra_list_diversity(Xn, rows))
        if len(rows) == 0:
            sim.append(nan)
            ncl.append(nan)
            pop.append(nan)
            continue
        srow = int(items.rows([int(sid)])[0])
        s = Xn[rows] @ Xn[srow].T
        s = np.asarray(s.todense() if hasattr(s, "todense") else s)
        sim.append(float(s.mean()))
        ncl.append(float(len(np.unique(clusters[rows]))))
        pop.append(float(items.popularity_pct[rows].mean()))
    return {
        "ild": np.asarray(ild),
        "seed_sim": np.asarray(sim),
        "n_clusters": np.asarray(ncl),
        "pop_pct": np.asarray(pop),
    }


def coverage_ci(
    lists: Sequence[Sequence[int]], n_catalog: int, n_boot: int, seed: int
) -> tuple[float, float, float]:
    """Coverage = |union of lists| / n_catalog, with a re-centred bootstrap over seeds."""
    arrs = [np.asarray(x, dtype=np.int64) for x in lists]
    if not arrs:
        return (float("nan"),) * 3  # type: ignore[return-value]
    point = len(np.unique(np.concatenate(arrs))) / n_catalog
    if len(arrs) < 2:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(arrs), size=len(arrs))
        vals[b] = len(np.unique(np.concatenate([arrs[i] for i in pick]))) / n_catalog
    # Resampling seeds with replacement repeats lists, so the union of a
    # resample is smaller than the point estimate. Re-centre the percentile
    # interval on the point estimate (spread kept, bias removed).
    q_low, q_high = np.quantile(vals, [0.025, 0.975])
    shift = point - float(vals.mean())
    return (point, float(q_low) + shift, float(q_high) + shift)


def summarize(
    lists: Sequence[Sequence[int]],
    seed_ids: Sequence[int],
    items: ItemIndex,
    Xn: Any,
    clusters: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """metric -> {mean, low, high} for one policy."""
    per = per_list_metrics(lists, seed_ids, items, Xn, clusters)
    out: dict[str, dict[str, float]] = {}
    for key, vals in per.items():
        m, lo, hi = bootstrap_ci(vals, n_boot, seed)
        out[key] = {"mean": m, "low": lo, "high": hi}
    m, lo, hi = coverage_ci(lists, len(items.movie_ids), n_boot, seed)
    out["coverage"] = {"mean": m, "low": lo, "high": hi}
    return out


def format_table(results: dict[str, dict[str, dict[str, float]]]) -> str:
    """Markdown table, cells `mean [low, high]`."""
    head = "| policy | " + " | ".join(h for _, h in COLUMNS) + " |"
    rows = [head, "|---|" + "---|" * len(COLUMNS)]
    for name, res in results.items():
        cells = []
        for key, _ in COLUMNS:
            r = res[key]
            d = 2 if key == "n_clusters" else 3
            cells.append(f"{r['mean']:.{d}f} [{r['low']:.{d}f}, {r['high']:.{d}f}]")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def replace_block(text: str, marker: str, body: str) -> str:
    """Replace what sits between `<!-- marker -->` and `<!-- /marker -->`.

    Idempotent. Raises ValueError unless exactly one such block exists.
    """
    start, end = f"<!-- {marker} -->", f"<!-- /{marker} -->"
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if len(pat.findall(text)) != 1:
        raise ValueError(f"expected exactly one {start} ... {end} block")
    return pat.sub(lambda _: f"{start}\n{body}\n{end}", text)


def run(
    items: ItemIndex,
    knn: KnnPolicy,
    clusters: np.ndarray,
    cfg: dict[str, Any],
    div_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Lists for both policies on sampled seed films, and their metrics."""
    rng = np.random.default_rng(int(cfg["seed"]))
    n_seeds = min(int(cfg["n_seeds"]), len(items.movie_ids))
    pick = np.sort(rng.choice(len(items.movie_ids), n_seeds, replace=False))
    seed_ids = items.movie_ids[pick].tolist()
    n = int(cfg["n"])
    n_boot = int(cfg.get("n_boot", 1000))
    div = DiversifiedKnnPolicy(
        knn,
        clusters,
        pool_factor=int(div_cfg["pool_factor"]),
        max_per_cluster=int(div_cfg["max_per_cluster"]),
    )
    results: dict[str, Any] = {}
    all_lists: dict[str, list[list[int]]] = {}
    for policy in (knn, div):
        lists = make_lists(policy, items, seed_ids, n)
        all_lists[policy.name] = lists
        results[policy.name] = summarize(
            lists, seed_ids, items, knn.Xn, clusters, n_boot, int(cfg["seed"])
        )
    overlap = float(
        np.mean(
            [
                len(set(x) & set(y)) / max(len(x), 1)
                for x, y in zip(all_lists[knn.name], all_lists[div.name], strict=True)
            ]
        )
    )
    return {
        "meta": {
            "n_seeds": n_seeds,
            "seed": int(cfg["seed"]),
            "n": n,
            "n_boot": n_boot,
            "n_catalog": int(len(items.movie_ids)),
            "n_clusters_total": int(len(np.unique(clusters))),
            "pool_factor": div.pool_factor,
            "max_per_cluster": div.max_per_cluster,
            "mean_overlap_with_knn": overlap,
        },
        "policies": results,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--curated-dir", default="data/curated")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--out", default="data/eval/seed_lists.json")
    ap.add_argument("--doc", default="docs/experiments/E002_clustering.md")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.params).read_text())
    feat, cur = Path(args.features_dir), Path(args.curated_dir)
    items = ItemIndex.from_paths(
        cur / "catalog.parquet", cur / "movies.parquet", cur / "movie_genres.parquet"
    )
    vectors = load_item_vectors(
        feat / "item_vectors.npz", feat / "manifest.json", cfg["features"]["weights"]
    )
    knn = KnnPolicy(items, vectors)
    clusters = load_clusters(feat / "clusters.parquet", items)
    result = run(items, knn, clusters, cfg["seed_lists"], cfg["recsys"]["diversify"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    doc = Path(args.doc)
    table = format_table(result["policies"])
    doc.write_text(replace_block(doc.read_text(), MARKER, table))
    print(table)


if __name__ == "__main__":
    main()
