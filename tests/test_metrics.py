import math

import numpy as np
import pytest

from apps.eval.metrics import (
    aggregate,
    bootstrap_ci,
    cohort_labels,
    coverage,
    ranking_metrics,
    session_metrics,
    source_metrics,
    user_pop_score,
)
from apps.eval.simulator import ShownCard, SimUser
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action


def _items(n: int = 10) -> ItemIndex:
    # movie_ids 1..n, popularity increasing with id -> pct = (id-1)/(n-1)
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.arange(1, n + 1, dtype=np.float64),
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _card(mid: int, action: Action, rnd: int, pos: int = 0) -> ShownCard:
    return ShownCard(mid, action, rnd, pos, "t")


# ---- session_metrics -----------------------------------------------------


def test_session_yields_by_hand() -> None:
    items = _items()
    cards = [
        _card(1, Action.LIKE, 0),
        _card(2, Action.DISLIKE, 0),
        _card(3, Action.SEEN_NEUTRAL, 0),
        _card(4, Action.WATCHLIST, 0),
        _card(5, Action.SKIP, 1),
        _card(10, Action.SKIP, 1),
        _card(6, Action.WATCHLIST, 1),
        _card(7, Action.SKIP, 1),
    ]
    m = session_metrics(cards, items, None)
    assert m["history_yield"] == pytest.approx(100 * 3 / 8)
    assert m["label_yield"] == pytest.approx(100 * 2 / 8)
    assert m["watchlist_yield"] == pytest.approx(100 * 2 / 8)
    pct = [(i - 1) / 9 for i in (1, 2, 3, 4, 5, 10, 6, 7)]
    assert m["pop_pct"] == pytest.approx(np.mean(pct))
    assert math.isnan(m["ild"])


def test_session_empty_is_nan() -> None:
    m = session_metrics([], _items(), None)
    assert set(m) == {
        "history_yield",
        "label_yield",
        "watchlist_yield",
        "tail_watchlist_yield",
        "ild",
        "pop_pct",
    }
    assert all(math.isnan(v) for v in m.values())


def _vectors() -> np.ndarray:
    # rows for movie_ids 1..4: e0, e0, e1, e2 (already L2-normalised)
    v = np.zeros((10, 3))
    v[0, 0] = v[1, 0] = 1.0
    v[2, 1] = 1.0
    v[3, 2] = 1.0
    v[4:, 0] = 1.0
    return v


def test_ild_identical_zero_orthogonal_one_and_batch_mean() -> None:
    items = _items()
    v = _vectors()
    same = [_card(1, Action.SKIP, 0), _card(2, Action.SKIP, 0)]
    orth = [_card(3, Action.SKIP, 1), _card(4, Action.SKIP, 1)]
    assert session_metrics(same, items, v)["ild"] == pytest.approx(0.0)
    assert session_metrics(orth, items, v)["ild"] == pytest.approx(1.0)
    # mean over batches (not over pooled pairs)
    assert session_metrics(same + orth, items, v)["ild"] == pytest.approx(0.5)


def test_ild_ignores_singleton_batches() -> None:
    items = _items()
    v = _vectors()
    cards = [
        _card(3, Action.SKIP, 0),
        _card(4, Action.SKIP, 0),
        _card(1, Action.SKIP, 1),  # singleton batch ignored
    ]
    assert session_metrics(cards, items, v)["ild"] == pytest.approx(1.0)
    only_single = [_card(1, Action.SKIP, 0)]
    assert math.isnan(session_metrics(only_single, items, v)["ild"])


def test_ild_sparse_equals_dense() -> None:
    sp = pytest.importorskip("scipy.sparse")
    items = _items()
    v = _vectors()
    cards = [
        _card(1, Action.SKIP, 0),
        _card(3, Action.SKIP, 0),
        _card(4, Action.SKIP, 0),
        _card(2, Action.SKIP, 1),
        _card(3, Action.SKIP, 1),
    ]
    dense = session_metrics(cards, items, v)["ild"]
    sparse = session_metrics(cards, items, sp.csr_matrix(v))["ild"]
    assert sparse == pytest.approx(dense)
    rd = ranking_metrics([1, 3, 4], {1}, 3, items, v)["ild"]
    rs = ranking_metrics([1, 3, 4], {1}, 3, items, sp.csr_matrix(v))["ild"]
    assert rs == pytest.approx(rd)


# ---- ranking_metrics -----------------------------------------------------


def test_ranking_recall_ndcg_by_hand() -> None:
    items = _items()
    m = ranking_metrics([5, 1, 6, 2], {1, 2}, 4, items, None)
    assert m["recall_at_k"] == 1.0
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert m["ndcg_at_k"] == pytest.approx(expected)
    assert m["hit_rate_at_k"] == 1.0
    assert m["pop_pct"] == pytest.approx(np.mean([4, 0, 5, 1]) / 9)
    assert math.isnan(m["ild"])


def test_ranking_perfect_and_miss() -> None:
    items = _items()
    perfect = ranking_metrics([1, 2, 3], {1, 2}, 3, items, None)
    assert perfect["ndcg_at_k"] == pytest.approx(1.0)
    miss = ranking_metrics([5, 6, 7], {1, 2}, 3, items, None)
    assert miss["recall_at_k"] == 0.0
    assert miss["ndcg_at_k"] == 0.0
    assert miss["hit_rate_at_k"] == 0.0


def test_ranking_truncates_to_k_and_ideal_capped_by_k() -> None:
    items = _items()
    # relevant has 3 films but k=2: a hit at rank 1 and 2 is perfect ndcg
    m = ranking_metrics([1, 2, 3], {1, 2, 3}, 2, items, None)
    assert m["ndcg_at_k"] == pytest.approx(1.0)
    assert m["recall_at_k"] == pytest.approx(2 / 3)
    # a relevant film beyond k does not count
    m = ranking_metrics([5, 6, 1], {1}, 2, items, None)
    assert m["recall_at_k"] == 0.0


def test_ranking_empty_relevant_is_nan() -> None:
    m = ranking_metrics([1, 2], set(), 2, _items(), None)
    assert math.isnan(m["recall_at_k"])
    assert math.isnan(m["ndcg_at_k"])
    assert math.isnan(m["hit_rate_at_k"])
    assert not math.isnan(m["pop_pct"])


def test_ranking_ild() -> None:
    m = ranking_metrics([3, 4], {3}, 2, _items(), _vectors())
    assert m["ild"] == pytest.approx(1.0)


# ---- coverage ------------------------------------------------------------


def test_coverage() -> None:
    assert coverage([[1, 2, 3], [3, 4], []], 10) == pytest.approx(0.4)
    assert coverage([], 10) == 0.0
    assert math.isnan(coverage([[1]], 0))


# ---- bootstrap / aggregate ----------------------------------------------


def test_bootstrap_edge_cases() -> None:
    assert all(math.isnan(x) for x in bootstrap_ci([], 100, 0))
    assert all(math.isnan(x) for x in bootstrap_ci([float("nan")], 100, 0))
    assert bootstrap_ci([3.0], 100, 0) == (3.0, 3.0, 3.0)
    assert bootstrap_ci([3.0, float("nan")], 100, 0) == (3.0, 3.0, 3.0)


def test_bootstrap_deterministic_and_contains_mean() -> None:
    rng = np.random.default_rng(1)
    vals = rng.normal(5, 2, size=40)
    a = bootstrap_ci(vals, 500, 7)
    b = bootstrap_ci(vals, 500, 7)
    c = bootstrap_ci(vals, 500, 8)
    assert a == b
    assert a != c
    mean, lo, hi = a
    assert mean == pytest.approx(vals.mean())
    assert lo <= mean <= hi


def test_bootstrap_narrows_with_more_users() -> None:
    rng = np.random.default_rng(2)
    vals = rng.normal(0, 1, size=400)
    _, lo_s, hi_s = bootstrap_ci(vals[:20], 500, 0)
    _, lo_l, hi_l = bootstrap_ci(vals, 500, 0)
    assert hi_l - lo_l < hi_s - lo_s


def test_aggregate_is_per_user_not_pooled() -> None:
    # user A has 1000 cards all hits, user B has 2 cards no hits
    a = {"history_yield": 100.0}
    b = {"history_yield": 0.0}
    agg = aggregate([a, b], 200, 0)
    assert agg["history_yield"]["mean"] == pytest.approx(50.0)
    assert agg["history_yield"]["n_users"] == 2
    assert agg["history_yield"]["ci_low"] <= 50.0 <= agg["history_yield"]["ci_high"]


def test_aggregate_drops_nan_per_metric() -> None:
    per_user = [
        {"recall_at_k": 1.0, "ild": float("nan")},
        {"recall_at_k": 0.0, "ild": 0.4},
        {"recall_at_k": float("nan")},
    ]
    agg = aggregate(per_user, 100, 0)
    assert agg["recall_at_k"]["n_users"] == 2
    assert agg["recall_at_k"]["mean"] == pytest.approx(0.5)
    assert agg["ild"]["n_users"] == 1
    assert agg["ild"]["mean"] == pytest.approx(0.4)
    assert set(agg["ild"]) == {"mean", "ci_low", "ci_high", "n_users"}


def test_aggregate_empty() -> None:
    assert aggregate([], 10, 0) == {}


# ---- long tail -----------------------------------------------------------


def test_tail_watchlist_yield_by_hand() -> None:
    items = _items()  # pct of film m is (m-1)/9; tail (< 0.5) = films 1..5
    cards = [
        _card(1, Action.WATCHLIST, 0),  # tail watchlist
        _card(2, Action.LIKE, 0),  # tail, not watchlist
        _card(6, Action.WATCHLIST, 0),  # head watchlist
        _card(5, Action.WATCHLIST, 1),  # tail watchlist (pct 4/9 < 0.5)
    ]
    m = session_metrics(cards, items, None)
    assert m["tail_watchlist_yield"] == pytest.approx(100 * 2 / 4)
    assert m["watchlist_yield"] == pytest.approx(100 * 3 / 4)
    m = session_metrics(cards, items, None, tail_pct=0.2)  # only films 1, 2
    assert m["tail_watchlist_yield"] == pytest.approx(100 * 1 / 4)
    # the other metrics do not depend on tail_pct
    assert m["history_yield"] == pytest.approx(100 * 1 / 4)
    assert m["pop_pct"] == pytest.approx(np.mean([0, 1, 5, 4]) / 9)


def test_tail_recall_at_k_by_hand() -> None:
    items = _items()
    # relevant: tail films 1, 2 and head film 8; the list hits 1 and 8
    m = ranking_metrics([1, 8, 6], {1, 2, 8}, 3, items, None)
    assert m["tail_recall_at_k"] == pytest.approx(1 / 2)
    assert m["recall_at_k"] == pytest.approx(2 / 3)
    # tail films beyond k do not count
    m = ranking_metrics([8, 6, 1], {1, 2, 8}, 2, items, None)
    assert m["tail_recall_at_k"] == 0.0
    # no tail relevant film: NaN, while the other metrics stay defined
    m = ranking_metrics([8, 1], {8, 9}, 2, items, None)
    assert math.isnan(m["tail_recall_at_k"])
    assert m["recall_at_k"] == pytest.approx(1 / 2)
    # no relevant film at all: NaN too
    assert math.isnan(ranking_metrics([1], set(), 1, items, None)["tail_recall_at_k"])
    m = ranking_metrics([1, 8], {1, 2, 8}, 2, items, None, tail_pct=0.2)
    assert m["tail_recall_at_k"] == pytest.approx(1 / 2)


# ---- source_metrics ------------------------------------------------------


def test_source_metrics_two_sources() -> None:
    cards = [
        ShownCard(1, Action.LIKE, 0, 0, "history"),
        ShownCard(2, Action.WATCHLIST, 0, 1, "history"),
        ShownCard(3, Action.SKIP, 0, 2, "history"),
        ShownCard(4, Action.SKIP, 0, 3, "history"),
        ShownCard(5, Action.WATCHLIST, 1, 0, "discovery"),
        ShownCard(6, Action.DISLIKE, 1, 1, "discovery"),
    ]
    m = source_metrics(cards)
    assert set(m) == {
        "share:history",
        "history_yield:history",
        "watchlist_yield:history",
        "share:discovery",
        "history_yield:discovery",
        "watchlist_yield:discovery",
    }
    assert m["share:history"] + m["share:discovery"] == pytest.approx(1.0)
    assert m["share:history"] == pytest.approx(4 / 6)
    assert m["history_yield:history"] == pytest.approx(100 * 1 / 4)
    assert m["watchlist_yield:history"] == pytest.approx(100 * 1 / 4)
    assert m["share:discovery"] == pytest.approx(2 / 6)
    assert m["history_yield:discovery"] == pytest.approx(100 * 1 / 2)
    assert m["watchlist_yield:discovery"] == pytest.approx(100 * 1 / 2)
    assert source_metrics([]) == {}


def test_source_metrics_absent_source_averages_over_users_that_had_it() -> None:
    a = source_metrics([ShownCard(1, Action.WATCHLIST, 0, 0, "explore")])
    b = source_metrics([ShownCard(2, Action.SKIP, 0, 0, "history")])
    agg = aggregate([a, b], 20, 0)
    assert agg["share:explore"]["n_users"] == 1
    assert agg["share:history"]["n_users"] == 1
    assert agg["watchlist_yield:explore"]["mean"] == pytest.approx(100.0)


# ---- user niche score and cohorts ----------------------------------------


def test_user_pop_score_uses_likes_and_only_pre_cutoff() -> None:
    items = _items()  # pct of film m is (m-1)/9
    pre = {1: 5.0, 3: 4.0, 9: 2.0, 99: 5.0}  # 99 is not in the index
    user = SimUser(1, 100, pre, frozenset({10}))
    assert user_pop_score(user, items, 4.0) == pytest.approx(np.mean([0, 2]) / 9)
    # a post-cutoff blockbuster does not change it
    other = SimUser(1, 100, pre, frozenset({10, 9, 8}))
    assert user_pop_score(other, items, 4.0) == user_pop_score(user, items, 4.0)


def test_user_pop_score_falls_back_to_all_pre_films() -> None:
    items = _items()
    user = SimUser(1, 100, {2: 1.0, 4: 3.0, 99: 1.0}, frozenset({10}))
    assert user_pop_score(user, items, 4.0) == pytest.approx(np.mean([1, 3]) / 9)
    assert math.isnan(
        user_pop_score(SimUser(2, 100, {99: 5.0}, frozenset()), items, 4.0)
    )


def test_cohort_labels_terciles_and_nan() -> None:
    scores = [0.1, 0.9, 0.5, 0.2, 0.8, 0.4]
    assert cohort_labels(scores) == [
        "niche",
        "mainstream",
        "middle",
        "niche",
        "mainstream",
        "middle",
    ]
    assert cohort_labels([0.1, float("nan"), 0.9, 0.5]) == [
        "niche",
        "middle",
        "mainstream",
        "middle",
    ]
    assert cohort_labels([]) == []
    assert cohort_labels([float("nan")]) == ["middle"]
    # deterministic and independent of the order of the scores
    rev = cohort_labels(scores[::-1])
    assert rev == cohort_labels(scores)[::-1]
    # ties on a threshold fall to the lower cohort
    assert cohort_labels([0.5, 0.5, 0.5]) == ["niche"] * 3
