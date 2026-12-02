from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.eval import seed_lists
from apps.eval.simulator import SimUser, run_session
from apps.features.io import ItemVectors
from apps.recsys.diversified import DiversifiedKnnPolicy, load_clusters
from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy
from apps.recsys.policy import Action, UserState

N = 12


def _items(n: int = N) -> ItemIndex:
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.arange(n, 0, -1, dtype=np.float64),
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _vectors(n: int = N) -> ItemVectors:
    """Item 1 is the query axis; items 2..n fall away from it in order, so the
    kNN order after liking film 1 is 2, 3, ..., n."""
    angles = np.linspace(0.0, np.pi / 2 - 0.05, n)
    dense = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    return ItemVectors(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        X=sp.csr_matrix(dense),
        blocks={"text": slice(0, 2)},
        missing={"text": np.zeros(n, dtype=bool)},
        weights={"text": 1.0},
    )


def _knn() -> KnnPolicy:
    return KnnPolicy(_items(), _vectors())


def _state(feedback: list[tuple[int, Action]]) -> UserState:
    return UserState(
        user_id=1,
        eligible=np.arange(1, N + 1, dtype=np.int64),
        feedback=feedback,
    )


LIKE1 = [(1, Action.LIKE)]
# Rows 0..11 -> films 1..12; films 2..7 all in cluster 0.
CLUSTERS = np.array([9, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3])


def _ids(cards) -> list[int]:  # type: ignore[no-untyped-def]
    return [c.movie_id for c in cards]


def test_knn_order_is_as_assumed() -> None:
    assert _ids(_knn().next_cards(_state(LIKE1), 11)) == list(range(2, 13))


def test_cap_respected_and_order_follows_knn() -> None:
    p = DiversifiedKnnPolicy(_knn(), CLUSTERS, pool_factor=3, max_per_cluster=2)
    cards = p.next_cards(_state(LIKE1), 4)
    # pool = films 2..12; cluster 0 admits 2,3 only; then 8, 9 (cluster 1).
    assert _ids(cards) == [2, 3, 8, 9]
    counts = np.bincount(CLUSTERS[[c.movie_id - 1 for c in cards]])
    assert counts.max() <= 2
    scores = [c.score for c in cards if c.score is not None]
    assert len(scores) == len(cards)
    assert scores == sorted(scores, reverse=True)
    assert {c.source for c in cards} == {"knn-diverse"}


def test_fill_up_when_pool_has_too_few_clusters() -> None:
    one = np.zeros(N, dtype=np.int64)
    p = DiversifiedKnnPolicy(_knn(), one, pool_factor=2, max_per_cluster=1)
    cards = p.next_cards(_state(LIKE1), 4)
    # one cluster, cap 1: the cap passes only film 2, the rest is score-order fill.
    assert _ids(cards) == [2, 3, 4, 5]


def test_fill_up_is_limited_by_pool_size() -> None:
    p = DiversifiedKnnPolicy(_knn(), CLUSTERS, pool_factor=1, max_per_cluster=1)
    # pool of 4 (films 2..5, all cluster 0): cap passes 2, fill adds 3,4,5.
    assert _ids(p.next_cards(_state(LIKE1), 4)) == [2, 3, 4, 5]
    assert p.next_cards(_state(LIKE1), 0) == []


def test_cold_start_source_and_popularity_order() -> None:
    p = DiversifiedKnnPolicy(_knn(), CLUSTERS, pool_factor=3, max_per_cluster=2)
    cards = p.next_cards(_state([]), 3)
    assert {c.source for c in cards} == {"knn-diverse:cold"}
    # popularity descends with movie_id: pool 1..9; cluster 0 admits 2,3.
    assert _ids(cards) == [1, 2, 3]
    cards = p.next_cards(_state([]), 5)
    assert _ids(cards) == [1, 2, 3, 8, 9]


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        DiversifiedKnnPolicy(_knn(), CLUSTERS[:-1])
    with pytest.raises(ValueError):
        DiversifiedKnnPolicy(_knn(), CLUSTERS, max_per_cluster=0)
    with pytest.raises(ValueError):
        DiversifiedKnnPolicy(_knn(), CLUSTERS, pool_factor=0)


def test_contract_via_run_session() -> None:
    p = DiversifiedKnnPolicy(_knn(), CLUSTERS, pool_factor=2, max_per_cluster=2)
    eligible = np.arange(1, N + 1, dtype=np.int64)
    user = SimUser(user_id=1, cutoff_ts=1, pre={1: 5.0}, post=frozenset({3, 8}))
    cards = run_session(p, user, eligible, batch_size=3, n_rounds=3, seed=0)
    ids = [c.movie_id for c in cards]
    assert len(ids) == len(set(ids)) == 9
    assert cards[0].source == "knn-diverse:cold"


def test_load_clusters_alignment_and_missing(tmp_path: Path) -> None:
    items = _items(5)
    path = tmp_path / "clusters.parquet"
    # shuffled rows and an extra film outside the catalog
    df = pd.DataFrame({"movie_id": [99, 3, 1, 5, 2, 4], "cluster": [7, 2, 0, 4, 1, 3]})
    df.to_parquet(path)
    assert load_clusters(path, items).tolist() == [0, 1, 2, 3, 4]
    df.iloc[[1]].to_parquet(path)
    with pytest.raises(ValueError, match="no cluster label"):
        load_clusters(path, items)


def test_seed_list_aggregation() -> None:
    items = _items()
    knn = _knn()
    div = DiversifiedKnnPolicy(knn, CLUSTERS, pool_factor=3, max_per_cluster=2)
    seeds = [1, 5]
    lists_knn = seed_lists.make_lists(knn, items, seeds, 4)
    lists_div = seed_lists.make_lists(div, items, seeds, 4)
    assert lists_knn[0] == [2, 3, 4, 5]
    assert lists_div[0] == [2, 3, 8, 9]
    assert all(s not in ids for s, ids in zip(seeds, lists_div, strict=True))
    per = seed_lists.per_list_metrics(lists_div, seeds, items, knn.Xn, CLUSTERS)
    assert per["n_clusters"][0] == 2.0
    assert lists_knn[0] != lists_div[0]
    pk = seed_lists.per_list_metrics(lists_knn, seeds, items, knn.Xn, CLUSTERS)
    assert pk["n_clusters"][0] == 1.0
    assert 0.0 <= pk["seed_sim"][0] <= 1.0
    # diverse list is less similar to seed 1 but spread over more clusters
    assert per["seed_sim"][0] < pk["seed_sim"][0]
    assert pk["pop_pct"][0] == pytest.approx(items.popularity_pct[[1, 2, 3, 4]].mean())
    cov = seed_lists.coverage_ci(lists_knn, N, n_boot=50, seed=0)
    union = len({m for ids in lists_knn for m in ids})
    assert cov[0] == pytest.approx(union / N)
    assert cov[1] <= cov[0] <= cov[2]
    summ = seed_lists.summarize(lists_div, seeds, items, knn.Xn, CLUSTERS, 50, 0)
    assert set(summ) == {k for k, _ in seed_lists.COLUMNS}
    table = seed_lists.format_table({"a": summ})
    assert table.splitlines()[2].startswith("| a |")


def test_run_end_to_end_small() -> None:
    res = seed_lists.run(
        _items(),
        _knn(),
        CLUSTERS,
        {"n_seeds": 4, "seed": 0, "n": 3, "n_boot": 20},
        {"pool_factor": 3, "max_per_cluster": 2},
    )
    assert res["meta"]["n_seeds"] == 4
    assert set(res["policies"]) == {"knn-tfidf", "knn-diverse"}
    assert 0.0 <= res["meta"]["mean_overlap_with_knn"] <= 1.0


def test_replace_block_idempotent_and_errors() -> None:
    m = seed_lists.MARKER
    text = f"head\n<!-- {m} -->\nold\n<!-- /{m} -->\ntail\n"
    once = seed_lists.replace_block(text, m, "new")
    assert once == f"head\n<!-- {m} -->\nnew\n<!-- /{m} -->\ntail\n"
    assert seed_lists.replace_block(once, m, "new") == once
    with pytest.raises(ValueError, match="exactly one"):
        seed_lists.replace_block("no markers", m, "x")
    with pytest.raises(ValueError, match="exactly one"):
        seed_lists.replace_block(f"<!-- {m} -->\nonly start", m, "x")
    with pytest.raises(ValueError, match="exactly one"):
        seed_lists.replace_block(text + text, m, "x")
