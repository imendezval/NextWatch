from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.cluster.experiments import (
    choose_config,
    evaluate_k,
    fallback_config,
    genre_shares,
    keyword_lift,
    mean_pairwise_ari,
    reduce_vectors,
    representatives,
    sample_indices,
    sample_silhouette,
    select_cards,
    size_stats,
)


def _blobs(per: int = 40, seed: int = 0) -> tuple[sp.csr_matrix, np.ndarray]:
    """3 well-separated blobs in a sparse 60-dim space."""
    rng = np.random.default_rng(seed)
    rows, truth = [], []
    for c in range(3):
        for _ in range(per):
            v = np.zeros(60, dtype=np.float32)
            v[c * 20 : c * 20 + 20] = rng.uniform(0.5, 1.0, 20)
            v += rng.normal(0, 0.02, 60).astype(np.float32).clip(0)
            rows.append(v)
            truth.append(c)
    return sp.csr_matrix(np.array(rows)), np.array(truth)


def test_reduce_vectors_shape_and_unit_rows() -> None:
    X, _ = _blobs()
    Z, explained = reduce_vectors(X, 10, seed=0)
    assert Z.shape == (120, 10)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1.0, atol=1e-4)
    assert 0 < explained <= 1


def test_stability_is_one_on_separable_blobs() -> None:
    X, truth = _blobs()
    Z, _ = reduce_vectors(X, 10, seed=0)
    idx = sample_indices(len(Z), 100, seed=0)
    row, sets = evaluate_k(Z, 3, [0, 1, 2], idx, small=5)
    assert len(sets) == 3
    assert row["ari"] > 0.99
    assert row["silhouette"] > 0.5
    assert row["size_min"] == row["size_max"] == 40
    assert row["max_share_worst"] == 40 / 120
    # labels recover the blobs
    assert mean_pairwise_ari([sets[0], truth]) > 0.99


def test_mean_pairwise_ari_edge_cases() -> None:
    a = np.array([0, 0, 1, 1])
    assert mean_pairwise_ari([a]) == 1.0
    assert mean_pairwise_ari([a, np.array([1, 1, 0, 0])]) == 1.0


def test_size_stats_ignores_noise() -> None:
    labels = np.array([0] * 6 + [1] * 3 + [2] * 1 + [-1] * 10)
    s = size_stats(labels, small=4)
    assert s["n_clusters"] == 3
    assert s["min"] == 1
    assert s["median"] == 3
    assert s["max"] == 6
    assert s["max_share"] == 6 / 20
    assert s["n_small"] == 2
    assert size_stats(np.array([-1, -1]))["n_clusters"] == 0


def test_sample_silhouette_undefined_cases() -> None:
    Z = np.eye(5, dtype=np.float32)
    idx = np.arange(5)
    assert np.isnan(sample_silhouette(Z, np.zeros(5, dtype=np.int64), idx))
    assert np.isnan(sample_silhouette(Z, -np.ones(5, dtype=np.int64), idx))


def _rows() -> list[dict[str, Any]]:
    def row(k: int, ari: float, sil: float, share: float) -> dict[str, Any]:
        return {"k": k, "ari": ari, "silhouette": sil, "max_share_worst": share}

    return [
        row(16, 0.80, 0.10, 0.20),  # unstable-share: giant cluster
        row(32, 0.75, 0.12, 0.05),
        row(64, 0.74, 0.20, 0.03),  # within tie_tol of K=32, better silhouette
        row(128, 0.50, 0.30, 0.01),  # not stable enough
    ]


def test_choose_config_rule_and_tiebreak() -> None:
    chosen = choose_config(_rows(), min_ari=0.6, max_share=0.10, tie_tol=0.02)
    assert chosen is not None and chosen["k"] == 64
    strict = choose_config(_rows(), min_ari=0.6, max_share=0.10, tie_tol=0.0)
    assert strict is not None and strict["k"] == 32


def test_choose_config_no_clear_structure() -> None:
    assert choose_config(_rows(), min_ari=0.9, max_share=0.10, tie_tol=0.02) is None
    assert choose_config(_rows(), min_ari=0.6, max_share=0.001, tie_tol=0.02) is None
    assert fallback_config(_rows())["k"] == 16


def _tables() -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    ids = np.arange(100, 120)
    labels = np.array([0] * 10 + [1] * 10)
    genres = pd.DataFrame(
        {
            "movie_id": list(ids) + list(ids[:10]),
            "genre_name": ["Drama"] * 20 + ["Horror"] * 10,
        }
    )
    # "zombie" only on films of cluster 0; "rain" on every film (lift 1);
    # "rare" on 2 catalog films only (below the catalog floor)
    kw = []
    for m in ids[:6]:
        kw.append((m, 1, "zombie"))
    for m in ids:
        kw.append((m, 2, "rain"))
    for m in ids[:2]:
        kw.append((m, 3, "rare"))
    keywords = pd.DataFrame(kw, columns=["movie_id", "keyword_id", "keyword_name"])
    return ids, labels, genres, keywords


def test_genre_shares() -> None:
    ids, labels, genres, _ = _tables()
    gs = genre_shares(ids, labels, genres)
    assert gs[0][0] == ("Drama", 1.0)
    assert gs[0][1] == ("Horror", 1.0)
    assert gs[1] == [("Drama", 1.0)]


def test_keyword_lift() -> None:
    ids, labels, _, keywords = _tables()
    out = keyword_lift(
        ids, labels, keywords, min_catalog_films=5, min_cluster_films=3, top=5
    )
    names = [k for k, _, _ in out[0]]
    assert names == ["zombie", "rain"]  # "rare" is below the catalog floor
    zombie = dict((k, (lift, share)) for k, lift, share in out[0])["zombie"]
    # share in cluster 0.6, share in catalog 0.3 -> lift 2
    assert abs(zombie[0] - 2.0) < 1e-9
    assert abs(zombie[1] - 0.6) < 1e-9
    assert [k for k, _, _ in out[1]] == ["rain"]
    assert abs(out[1][0][1] - 1.0) < 1e-9


def test_representatives_closest_to_centroid() -> None:
    Z = np.array(
        [[1, 0], [0.99, 0.14], [0.8, 0.6], [0, 1], [0.1, 0.99]], dtype=np.float32
    )
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    labels = np.array([0, 0, 0, 1, 1])
    reps = representatives(Z, labels, 0, 2)
    assert reps == [1, 0] or reps == [1, 2]
    assert reps[0] == 1  # the middle one is closest to the centroid
    assert set(representatives(Z, labels, 1, 5)) == {3, 4}
    assert representatives(Z, labels, 7, 3) == []


def test_select_cards() -> None:
    cards = [{"cluster": i, "size": 10 + i} for i in range(8)]
    assert select_cards(cards, max_full_k=8, n_largest=2, n_smallest=1) == cards
    picked = select_cards(cards, max_full_k=4, n_largest=2, n_smallest=1)
    assert [c["cluster"] for c in picked] == [7, 6, 0]
