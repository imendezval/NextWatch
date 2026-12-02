"""M3.4 clustering experiments (research track, item-only).

Reduce the weighted item vectors with TruncatedSVD, run K-means for several K
and seeds, run HDBSCAN, measure silhouette / stability / size distribution,
write cluster cards, a UMAP view and the chosen labels. Item metadata only:
no user data and no MovieLens.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from sklearn.cluster import HDBSCAN, KMeans  # type: ignore[import-untyped]
from sklearn.decomposition import TruncatedSVD  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    adjusted_rand_score,
    silhouette_score,
)

from apps.features.io import ItemVectors, load_item_vectors, normalized_rows


# ---------------------------------------------------------------- reduction
def l2_rows(Z: np.ndarray) -> np.ndarray:
    """L2-normalize dense rows; zero rows stay zero."""
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.divide(Z, norms, out=np.zeros_like(Z), where=norms > 0)


def reduce_vectors(X: sp.csr_matrix, dim: int, seed: int) -> tuple[np.ndarray, float]:
    """Row-normalize, TruncatedSVD to `dim`, L2-normalize rows.

    After the last step Euclidean K-means on the result behaves like cosine
    K-means. Returns (Z, total explained variance ratio).
    """
    Xn = normalized_rows(X)
    dim = max(1, min(dim, Xn.shape[1] - 1, Xn.shape[0] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    Z = svd.fit_transform(Xn).astype(np.float32)
    return l2_rows(Z), float(svd.explained_variance_ratio_.sum())


# ------------------------------------------------------------------ K-means
def kmeans_labels(Z: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, float]:
    """One full K-means run (k-means++, n_init=1 so the seed is the variation)."""
    km = KMeans(n_clusters=k, n_init=1, random_state=seed)
    labels = km.fit_predict(Z)
    return labels.astype(np.int64), float(km.inertia_)


def size_stats(labels: np.ndarray, small: int = 20) -> dict[str, float]:
    """Size distribution of non-noise clusters (label -1 is noise)."""
    kept = labels[labels >= 0]
    sizes = np.bincount(kept) if len(kept) else np.zeros(0, dtype=np.int64)
    sizes = sizes[sizes > 0]
    if len(sizes) == 0:
        return {
            "n_clusters": 0,
            "min": 0,
            "median": 0.0,
            "max": 0,
            "max_share": 0.0,
            "n_small": 0,
        }
    return {
        "n_clusters": int(len(sizes)),
        "min": int(sizes.min()),
        "median": float(np.median(sizes)),
        "max": int(sizes.max()),
        "max_share": float(sizes.max() / len(labels)),
        "n_small": int((sizes < small).sum()),
    }


def mean_pairwise_ari(label_sets: list[np.ndarray]) -> float:
    """Mean adjusted Rand index over all pairs of labelings (1.0 if only one)."""
    if len(label_sets) < 2:
        return 1.0
    return float(
        np.mean(
            [
                adjusted_rand_score(a, b)
                for a, b in itertools.combinations(label_sets, 2)
            ]
        )
    )


def sample_indices(n: int, size: int, seed: int) -> np.ndarray:
    """Fixed random sample (sorted) of row positions."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(size, n), replace=False))


def sample_silhouette(Z: np.ndarray, labels: np.ndarray, idx: np.ndarray) -> float:
    """Cosine silhouette on the sample rows, noise (-1) excluded; nan if undefined."""
    sub = labels[idx]
    keep = sub >= 0
    n_labels = len(np.unique(sub[keep]))
    if n_labels < 2 or n_labels >= keep.sum():
        return float("nan")
    return float(silhouette_score(Z[idx][keep], sub[keep], metric="cosine"))


def evaluate_k(
    Z: np.ndarray, k: int, seeds: list[int], idx: np.ndarray, small: int
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run K-means for every seed and summarise (metrics row, label sets)."""
    label_sets: list[np.ndarray] = []
    inertias: list[float] = []
    sils: list[float] = []
    for s in seeds:
        labels, inertia = kmeans_labels(Z, k, s)
        label_sets.append(labels)
        inertias.append(inertia)
        sils.append(sample_silhouette(Z, labels, idx))
    per_seed = [size_stats(lab, small) for lab in label_sets]
    row: dict[str, Any] = {
        "k": k,
        "silhouette": float(np.nanmean(sils)),
        "ari": mean_pairwise_ari(label_sets),
        "inertia": float(np.mean(inertias)),
        # size distribution of the first seed (the one that is written out)
        **{f"size_{key}": val for key, val in per_seed[0].items()},
        # worst case over seeds, used by the share rule
        "max_share_worst": float(max(p["max_share"] for p in per_seed)),
    }
    return row, label_sets


# ------------------------------------------------------------------ HDBSCAN
def run_hdbscan(
    Z: np.ndarray,
    dim: int,
    min_cluster_size: int,
    min_samples: int,
    idx: np.ndarray,
    small: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """HDBSCAN on the first `dim` SVD components (re-normalized)."""
    Zh = l2_rows(Z[:, :dim]) if dim < Z.shape[1] else Z
    hdb = HDBSCAN(
        min_cluster_size=min_cluster_size, min_samples=min_samples, n_jobs=-1, copy=True
    )
    labels = hdb.fit_predict(Zh).astype(np.int64)
    stats = size_stats(labels, small)
    row: dict[str, Any] = {
        "dim": int(Zh.shape[1]),
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "noise_share": float((labels < 0).mean()),
        "silhouette_non_noise": sample_silhouette(Zh, labels, idx),
        **{f"size_{key}": val for key, val in stats.items()},
    }
    return row, labels


# ----------------------------------------------------------- choice of K
def choose_config(
    rows: list[dict[str, Any]], min_ari: float, max_share: float, tie_tol: float
) -> dict[str, Any] | None:
    """Pick K by the documented rule, or None ("no clear structure").

    Qualifying: mean pairwise ARI >= min_ari and the largest cluster holds at
    most `max_share` of the films in every seed. Among qualifying rows take the
    best ARI; rows within `tie_tol` of it are tied and the best silhouette wins.
    """
    ok = [r for r in rows if r["ari"] >= min_ari and r["max_share_worst"] <= max_share]
    if not ok:
        return None
    best_ari = max(r["ari"] for r in ok)
    tied = [r for r in ok if r["ari"] >= best_ari - tie_tol]
    return max(tied, key=lambda r: (r["silhouette"], r["ari"]))


def fallback_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """When nothing qualifies: the row with the best ARI (labels still written)."""
    return max(rows, key=lambda r: (r["ari"], r["silhouette"]))


# ------------------------------------------------------------------- cards
def _cluster_of(
    movie_ids: np.ndarray, labels: np.ndarray, table: pd.DataFrame
) -> pd.DataFrame:
    """Rows of `table` for catalog films, with their cluster label attached."""
    pos = pd.Series(np.arange(len(movie_ids)), index=movie_ids)
    sub = table[table["movie_id"].isin(movie_ids)]
    return sub.assign(cluster=labels[pos.loc[sub["movie_id"]].to_numpy()])


def genre_shares(
    movie_ids: np.ndarray, labels: np.ndarray, genres: pd.DataFrame
) -> dict[int, list[tuple[str, float]]]:
    """Per cluster: genres sorted by share of the cluster's films."""
    g = _cluster_of(
        movie_ids, labels, genres[["movie_id", "genre_name"]].drop_duplicates()
    )
    sizes = np.bincount(labels[labels >= 0])
    out: dict[int, list[tuple[str, float]]] = {}
    for c_key, grp in g[g["cluster"] >= 0].groupby("cluster"):
        c = int(np.asarray(c_key))
        counts = grp["genre_name"].value_counts()
        out[c] = [(str(name), float(cnt / sizes[c])) for name, cnt in counts.items()]
    return out


def keyword_lift(
    movie_ids: np.ndarray,
    labels: np.ndarray,
    keywords: pd.DataFrame,
    min_catalog_films: int = 10,
    min_cluster_films: int = 3,
    top: int = 5,
) -> dict[int, list[tuple[str, float, float]]]:
    """Per cluster: top keywords by lift = share in cluster / share in catalog.

    Only keywords on at least `min_catalog_films` catalog films, and on at
    least `min_cluster_films` films of the cluster (a lift from one film is
    noise). Returns (keyword, lift, share in cluster) tuples.
    """
    kw = _cluster_of(
        movie_ids,
        labels,
        keywords[["movie_id", "keyword_id", "keyword_name"]].drop_duplicates(
            ["movie_id", "keyword_id"]
        ),
    )
    n = len(movie_ids)
    cat_counts = kw.groupby("keyword_name")["movie_id"].nunique()
    cat_counts = cat_counts[cat_counts >= min_catalog_films]
    sizes = np.bincount(labels[labels >= 0])
    out: dict[int, list[tuple[str, float, float]]] = {}
    sub = kw[(kw["cluster"] >= 0) & kw["keyword_name"].isin(cat_counts.index)]
    for c_key, grp in sub.groupby("cluster"):
        c = int(np.asarray(c_key))
        cnt = grp.groupby("keyword_name")["movie_id"].nunique()
        cnt = cnt[cnt >= min_cluster_films]
        share = cnt / sizes[c]
        lift = share / (cat_counts.loc[cnt.index] / n)
        order = lift.sort_values(ascending=False, kind="stable").head(top)
        out[c] = [
            (str(name), float(lift.loc[name]), float(share.loc[name]))
            for name in order.index
        ]
    return out


def representatives(
    Z: np.ndarray, labels: np.ndarray, cluster: int, n: int
) -> list[int]:
    """Row positions of the `n` members closest (cosine) to the cluster centroid."""
    members = np.flatnonzero(labels == cluster)
    if len(members) == 0:
        return []
    centroid = Z[members].mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    sims = Z[members] @ centroid
    order = np.argsort(-sims, kind="stable")[:n]
    return [int(members[i]) for i in order]


def block_profile(
    iv: ItemVectors, labels: np.ndarray
) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    """Which feature block holds a cluster together.

    In the weighted space a block's squared centroid norm is at most its weight;
    cohesion = ||centroid_block||^2 / weight is the mean within-cluster cosine
    of that block (0..1). Returns per-cluster cohesion and the overall
    size-weighted mean per block.
    """
    k = int(labels.max()) + 1
    member = sp.csr_matrix(
        (np.ones(len(labels), dtype=np.float32), (labels, np.arange(len(labels)))),
        shape=(k, len(labels)),
    )
    sizes = np.asarray(member.sum(axis=1)).ravel()
    per: dict[int, dict[str, float]] = {c: {} for c in range(k)}
    overall: dict[str, float] = {}
    for name, sl in iv.blocks.items():
        cent = sp.csr_matrix(member @ iv.X[:, sl])
        cent = sp.csr_matrix(sp.diags(1.0 / np.maximum(sizes, 1)) @ cent)
        sq = np.asarray(cent.multiply(cent).sum(axis=1)).ravel()
        coh = sq / iv.weights[name]
        for c in range(k):
            per[c][name] = float(coh[c])
        overall[name] = float((coh * sizes).sum() / sizes.sum())
    return per, overall


def build_cards(
    Z: np.ndarray,
    labels: np.ndarray,
    movie_ids: np.ndarray,
    movies: pd.DataFrame,
    genres: pd.DataFrame,
    keywords: pd.DataFrame,
    cohesion: dict[int, dict[str, float]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """One card per cluster: size, genres, keywords by lift, representatives."""
    gs = genre_shares(movie_ids, labels, genres)
    ks = keyword_lift(
        movie_ids,
        labels,
        keywords,
        min_catalog_films=int(cfg["min_keyword_films"]),
        min_cluster_films=int(cfg["min_cluster_keyword_films"]),
        top=int(cfg["n_keywords"]),
    )
    info = movies.set_index("movie_id")
    sizes = np.bincount(labels[labels >= 0])
    cards: list[dict[str, Any]] = []
    for c in range(len(sizes)):
        reps = []
        for p in representatives(Z, labels, c, int(cfg["n_titles"])):
            row = info.loc[int(movie_ids[p])]
            reps.append(f"{row['title']} ({str(row['release_date'])[:4]})")
        coh = cohesion.get(c, {})
        cards.append(
            {
                "cluster": c,
                "size": int(sizes[c]),
                "genres": gs.get(c, [])[: int(cfg["n_genres"])],
                "keywords": ks.get(c, []),
                "titles": reps,
                "top_block": max(coh, key=lambda b: coh[b]) if coh else "",
                "cohesion": coh,
            }
        )
    return cards


def select_cards(
    cards: list[dict[str, Any]], max_full_k: int, n_largest: int, n_smallest: int
) -> list[dict[str, Any]]:
    """All cards if K <= max_full_k, else the largest and the smallest ones."""
    if len(cards) <= max_full_k:
        return cards
    by_size = sorted(cards, key=lambda x: (-x["size"], x["cluster"]))
    return by_size[:n_largest] + by_size[-n_smallest:]


def render_cards(cards: list[dict[str, Any]], title: str, total_clusters: int) -> str:
    """Markdown cluster cards."""
    lines = [f"# {title}", ""]
    if len(cards) < total_clusters:
        lines += [
            f"{len(cards)} of {total_clusters} clusters: the largest first, "
            "then the smallest.",
            "",
        ]
    for c in cards:
        genres = ", ".join(f"{g} {s:.0%}" for g, s in c["genres"]) or "none"
        kws = (
            ", ".join(f"{k} (x{lift:.0f}, {sh:.0%})" for k, lift, sh in c["keywords"])
            or "none"
        )
        lines += [
            f"## Cluster {c['cluster']} ({c['size']} films, "
            f"strongest block: {c['top_block']})",
            f"- Genres: {genres}",
            f"- Keywords by lift: {kws}",
            f"- Closest to centroid: {'; '.join(c['titles'])}",
            "",
        ]
    return "\n".join(lines)


# -------------------------------------------------------------------- UMAP
def plot_umap(
    Z: np.ndarray, labels: np.ndarray, path: Path, seed: int, cfg: dict[str, Any]
) -> None:
    """2D UMAP of the reduced vectors coloured by cluster. Viewing only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap  # type: ignore[import-untyped]

    emb = umap.UMAP(
        n_components=2,
        n_neighbors=int(cfg["n_neighbors"]),
        min_dist=float(cfg["min_dist"]),
        metric="cosine",
        random_state=seed,
        compatibility_layout=True,
    ).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("tab20")
    ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=[cmap(int(x) % 20) for x in labels],
        s=1.5,
        linewidths=0,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"UMAP of reduced item vectors, {labels.max() + 1} K-means clusters")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# -------------------------------------------------------------------- main
def run(
    features_dir: Path,
    curated_dir: Path,
    params: dict[str, Any],
    out_labels: Path,
    out_metrics: Path,
    out_cards: Path,
    out_umap: Path,
) -> dict[str, Any]:
    t0 = time.time()
    seed = int(params["seed"])
    small = int(params["small_cluster"])
    iv = load_item_vectors(
        features_dir / "item_vectors.npz", features_dir / "manifest.json"
    )
    Z, explained = reduce_vectors(iv.X, int(params["svd_dim"]), seed)
    n = len(iv.movie_ids)
    idx = sample_indices(n, int(params["silhouette_sample"]), seed)
    seeds = [seed + i for i in range(int(params["n_seeds"]))]
    print(
        f"reduced to {Z.shape[1]} dims, explained variance {explained:.3f}", flush=True
    )

    rows: list[dict[str, Any]] = []
    first_labels: dict[int, np.ndarray] = {}
    for k in params["ks"]:
        row, sets = evaluate_k(Z, int(k), seeds, idx, small)
        rows.append(row)
        first_labels[int(k)] = sets[0]
        print(
            f"K={k}: sil={row['silhouette']:.3f} ari={row['ari']:.3f} "
            f"max_share={row['size_max_share']:.3f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    h = params["hdbscan"]
    hdb_rows: list[dict[str, Any]] = []
    for dim in h["dims"]:
        hdb_row, _ = run_hdbscan(
            Z, int(dim), int(h["min_cluster_size"]), int(h["min_samples"]), idx, small
        )
        hdb_rows.append(hdb_row)
        print(f"HDBSCAN: {hdb_row} ({time.time() - t0:.0f}s)", flush=True)

    ch = params["choice"]
    chosen = choose_config(
        rows, float(ch["min_ari"]), float(ch["max_share"]), float(ch["tie_tol"])
    )
    used = chosen if chosen is not None else fallback_config(rows)
    k_used = int(used["k"])
    labels = first_labels[k_used]

    out_labels.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"movie_id": iv.movie_ids, "cluster": labels.astype(np.int32)}
    ).to_parquet(out_labels, index=False)

    movies = pd.read_parquet(
        curated_dir / "movies.parquet", columns=["movie_id", "title", "release_date"]
    )
    genres = pd.read_parquet(curated_dir / "movie_genres.parquet")
    keywords = pd.read_parquet(curated_dir / "movie_keywords.parquet")
    cohesion, overall = block_profile(iv, labels)
    cc = params["cards"]
    cards = build_cards(Z, labels, iv.movie_ids, movies, genres, keywords, cohesion, cc)
    shown = select_cards(
        cards, int(cc["max_full_k"]), int(cc["n_largest"]), int(cc["n_smallest"])
    )
    out_cards.parent.mkdir(parents=True, exist_ok=True)
    out_cards.write_text(
        render_cards(
            shown,
            f"E002 cluster cards (K-means K={k_used}, seed {seeds[0]})",
            len(cards),
        )
    )
    dominant: dict[str, int] = {}
    for c in cards:
        dominant[c["top_block"]] = dominant.get(c["top_block"], 0) + 1

    # baseline: the same size distribution with shuffled labels
    shuffled = np.random.default_rng(seed).permutation(labels)
    _, overall_shuffled = block_profile(iv, shuffled)
    sil_shuffled = sample_silhouette(Z, shuffled, idx)

    plot_umap(Z, labels, out_umap, seed, params["umap"])

    metrics: dict[str, Any] = {
        "n_items": int(n),
        "svd_dim": int(Z.shape[1]),
        "explained_variance": explained,
        "kmeans": "sklearn KMeans (full, k-means++, n_init=1 per seed)",
        "seeds": seeds,
        "silhouette_sample": int(len(idx)),
        "per_k": rows,
        "hdbscan": hdb_rows,
        "rule": dict(ch),
        "structure": chosen is not None,
        "chosen": {"k": k_used, "seed": seeds[0], "rule_met": chosen is not None},
        "chosen_row": used,
        "block_cohesion": overall,
        "block_cohesion_shuffled": overall_shuffled,
        "silhouette_shuffled": sil_shuffled,
        "strongest_block_counts": dominant,
        "run_seconds": time.time() - t0,
    }
    out_metrics.write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--curated-dir", default="data/curated")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--out-labels", default="data/features/clusters.parquet")
    ap.add_argument("--out-metrics", default="data/features/cluster_metrics.json")
    ap.add_argument("--out-cards", default="docs/experiments/E002_cards.md")
    ap.add_argument("--out-umap", default="docs/experiments/E002_umap.png")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.params).read_text())
    metrics = run(
        Path(args.features_dir),
        Path(args.curated_dir),
        cfg["cluster"],
        Path(args.out_labels),
        Path(args.out_metrics),
        Path(args.out_cards),
        Path(args.out_umap),
    )
    print(json.dumps(metrics["chosen"]))


if __name__ == "__main__":
    main()
