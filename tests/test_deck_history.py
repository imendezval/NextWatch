from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.eval.simulator import SimUser, run_session
from apps.features.io import normalized_rows
from apps.recsys.baselines import PopularityPolicy
from apps.recsys.deck.history import (
    HistoryParams,
    HistorySource,
    history_scores,
)
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState

N = 9
_NO_RELEASE = np.iinfo(np.int64).max
# Only the weight under test is non-zero; w_pop is small so one boost beats
# the popularity gap between adjacent films (pct step 1/8, times 0.1).
_POP_ONLY = HistoryParams(
    w_pop=1.0, w_sim=0.0, w_coll=0.0, w_people=0.0, w_era=0.0, max_per_collection=0
)


def _ts(year: int) -> int:
    return int(pd.Timestamp(year=year, month=6, day=1, tz="UTC").timestamp())


def _items(years: list[int | None] | None = None) -> ItemIndex:
    years = years or [2005] * N
    return ItemIndex(
        movie_ids=np.arange(1, N + 1, dtype=np.int64),
        popularity=np.arange(N, 0, -1, dtype=np.float64) * 10.0,  # id 1 most popular
        release_ts=np.array(
            [_NO_RELEASE if y is None else _ts(y) for y in years], dtype=np.int64
        ),
        genres=np.zeros((N, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _xn(similar: tuple[int, int] | None = None) -> sp.csr_matrix:
    """Orthogonal unit rows; optionally film similar[0] also points along
    film similar[1] (cosine 1/sqrt(2))."""
    x = np.eye(N, dtype=np.float32)
    if similar:
        x[similar[0] - 1, similar[1] - 1] = 1.0
    return normalized_rows(sp.csr_matrix(x))


_NO_FRAME = pd.DataFrame({"movie_id": [], "collection_id": []}, dtype="int64")


def _meta(
    items: ItemIndex,
    collections: dict[int, int] | None = None,
    directors: dict[int, int] | None = None,  # movie_id -> person_id
    cast: list[tuple[int, int, int]] | None = None,  # (movie_id, person_id, order)
) -> ItemMeta:
    coll = pd.DataFrame(
        [{"movie_id": m, "collection_id": c} for m, c in (collections or {}).items()],
        columns=["movie_id", "collection_id"],
    ).astype("int64")
    crew = pd.DataFrame(
        [
            {"movie_id": m, "person_id": p, "job": "Director"}
            for m, p in (directors or {}).items()
        ],
        columns=["movie_id", "person_id", "job"],
    )
    cst = pd.DataFrame(
        [
            {"movie_id": m, "person_id": p, "cast_order": float(o)}
            for m, p, o in (cast or [])
        ],
        columns=["movie_id", "person_id", "cast_order"],
    )
    return ItemMeta.from_frames(items, coll, crew, cst)


def _state(feedback: list[tuple[int, Action]], seed: int = 0) -> UserState:
    return UserState(
        user_id=1,
        eligible=np.arange(1, N + 1, dtype=np.int64),
        feedback=feedback,
        seed=seed,
    )


def _ids(cards) -> list[int]:  # type: ignore[no-untyped-def]
    return [c.movie_id for c in cards]


def _source(
    params: HistoryParams,
    meta: ItemMeta | None = None,
    xn: sp.csr_matrix | None = None,
    items: ItemIndex | None = None,
) -> HistorySource:
    items = items or _items()
    return HistorySource(
        items, xn if xn is not None else _xn(), meta or _meta(items), params
    )


# ---- cold start / popularity equivalence ---------------------------------


def test_cold_start_equals_popularity() -> None:
    items = _items()
    state = _state([])
    got = _source(HistoryParams()).next_cards(state, 6)
    assert _ids(got) == _ids(PopularityPolicy(items).next_cards(state, 6))
    assert all(c.source == "history" for c in got)


def test_all_boosts_zero_equals_popularity_with_seen_films() -> None:
    items = _items()
    state = _state([(8, Action.LIKE), (9, Action.DISLIKE), (5, Action.SKIP)])
    got = _source(_POP_ONLY, xn=_xn((7, 8))).next_cards(state, 6)
    assert _ids(got) == _ids(PopularityPolicy(items).next_cards(state, 6))


def test_boosts_ineffective_when_nothing_matches_equals_popularity() -> None:
    # Default weights, but no collection / people / similarity link at all and a
    # single decade: every candidate gets the same era affinity, so the order is
    # still the popularity order.
    items = _items()
    state = _state([(8, Action.LIKE)])
    got = _source(HistoryParams()).next_cards(state, 6)
    assert _ids(got) == _ids(PopularityPolicy(items).next_cards(state, 6))


# ---- each boost alone ----------------------------------------------------

_BOOST = dict(w_pop=0.1, max_per_collection=0)
_SEEN = [(8, Action.LIKE)]


def _top(src: HistorySource, feedback: list[tuple[int, Action]]) -> list[int]:
    return _ids(src.next_cards(_state(feedback), 20))


def test_collection_boost() -> None:
    items = _items()
    p = HistoryParams(w_sim=0, w_coll=0.3, w_people=0, w_era=0, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, _meta(items, collections={8: 5, 7: 5}))
    assert _top(src, _SEEN) == [7, 1, 2, 3, 4, 5, 6, 9]


def test_director_boost() -> None:
    items = _items()
    p = HistoryParams(w_sim=0, w_coll=0, w_people=0.2, w_era=0, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, _meta(items, directors={8: 42, 7: 42, 6: 43}))
    assert _top(src, _SEEN)[0] == 7
    assert _top(src, _SEEN)[1] == 1  # film 6's other director is not shared


def test_top_cast_boost_and_cast_order_three_does_not_count() -> None:
    items = _items()
    p = HistoryParams(w_sim=0, w_coll=0, w_people=0.2, w_era=0, **_BOOST)  # type: ignore[arg-type]
    meta = _meta(
        items,
        cast=[(8, 100, 2), (7, 100, 0), (8, 101, 3), (6, 101, 0)],
    )
    # 7 shares top-3 actor 100 with 8; 6 shares only 101, billed 4th in film 8.
    assert _top(_source(p, meta), _SEEN)[:2] == [7, 1]


def test_similarity_boost() -> None:
    p = HistoryParams(w_sim=0.3, w_coll=0, w_people=0, w_era=0, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, xn=_xn((7, 8)))
    assert _top(src, _SEEN)[:2] == [7, 1]


def test_negative_cosine_clips_to_zero() -> None:
    items = _items()
    x = np.eye(N, dtype=np.float32)
    x[6, 7] = -1.0  # film 7 points against film 8
    xn = normalized_rows(sp.csr_matrix(x))
    p = HistoryParams(w_sim=0.3, w_coll=0, w_people=0, w_era=0, **_BOOST)  # type: ignore[arg-type]
    assert _top(_source(p, xn=xn, items=items), _SEEN) == [1, 2, 3, 4, 5, 6, 7, 9]


def test_era_boost_dominant_decade() -> None:
    years: list[int | None] = [2005] * N
    years[6] = 1994  # film 7 shares the decade of the seen films
    years[7] = 1991  # seen
    years[8] = 1997  # seen
    items = _items(years)
    p = HistoryParams(w_sim=0, w_coll=0, w_people=0, w_era=0.1, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, items=items)
    assert _top(src, [(8, Action.LIKE), (9, Action.LIKE)])[0] == 7


def test_era_affinity_is_relative_to_dominant_decade() -> None:
    years: list[int | None] = [2005] * N
    years[7], years[8], years[5] = 1991, 1993, 1985  # seen: 1990s x2, 1980s x1
    years[6] = 1982  # candidate in the minority decade
    years[0] = None  # candidate with unknown release
    items = _items(years)
    meta = _meta(items)
    assert meta.decade[0] == -1 and meta.decade[6] == 1980
    p = HistoryParams(w_pop=0, w_sim=0, w_coll=0, w_people=0, w_era=1.0)
    state = _state([(8, Action.LIKE), (9, Action.LIKE), (6, Action.DISLIKE)])
    cand = np.array([0, 1, 6], dtype=np.int64)  # unknown, 2000s, 1980s
    s = history_scores(state, items, _xn(), meta, p, cand)
    np.testing.assert_allclose(s, [0.0, 0.0, 0.5])
    # a film in the dominant decade scores 1.0
    s2 = history_scores(state, items, _xn(), meta, p, np.array([7], dtype=np.int64))
    np.testing.assert_allclose(s2, [1.0])


# ---- what counts as seen -------------------------------------------------


@pytest.mark.parametrize("action", [Action.WATCHLIST, Action.NOT_FOR_ME, Action.SKIP])
def test_unseen_actions_create_no_boost(action: Action) -> None:
    items = _items()
    p = HistoryParams(w_sim=0.3, w_coll=0.3, w_people=0.2, w_era=0, **_BOOST)  # type: ignore[arg-type]
    meta = _meta(items, collections={8: 5, 7: 5}, directors={8: 42, 6: 42})
    src = _source(p, meta, xn=_xn((5, 8)))
    got = _top(src, [(8, action)])
    assert got == [1, 2, 3, 4, 5, 6, 7, 9]


@pytest.mark.parametrize("action", [Action.LIKE, Action.DISLIKE, Action.SEEN_NEUTRAL])
def test_seen_actions_all_boost(action: Action) -> None:
    items = _items()
    p = HistoryParams(w_sim=0, w_coll=0.3, w_people=0, w_era=0, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, _meta(items, collections={8: 5, 7: 5}))
    assert _top(src, [(8, action)])[0] == 7


# ---- dislikes: no boost (optional) and a penalty -------------------------


def test_boost_from_dislikes_off_drops_dislikes_from_every_boost() -> None:
    items = _items()
    meta = _meta(items, collections={8: 5, 7: 5}, directors={8: 42, 6: 42})
    p = HistoryParams(
        w_sim=0.3,
        w_coll=0.3,
        w_people=0.2,
        w_era=0,
        boost_from_dislikes=False,
        **_BOOST,  # type: ignore[arg-type]
    )
    src = _source(p, meta, xn=_xn((5, 8)))
    assert _top(src, [(8, Action.DISLIKE)]) == [1, 2, 3, 4, 5, 6, 7, 9]
    # likes and seen-neutral films still boost
    for action in (Action.LIKE, Action.SEEN_NEUTRAL):
        assert _top(src, [(8, action)])[:3] == [7, 5, 6]


def test_dislike_penalty_pushes_similar_films_down() -> None:
    p = HistoryParams(w_pop=1.0, w_sim=0, w_coll=0, w_people=0, w_era=0, w_neg=0.5)
    src = _source(p, xn=_xn((2, 8)))  # film 2 resembles disliked film 8
    # film 2: pop_pct 0.875 - 0.5 * cos 0.71 = 0.52, just above film 5's 0.5
    assert _top(src, [(8, Action.DISLIKE)]) == [1, 3, 4, 2, 5, 6, 7, 9]


@pytest.mark.parametrize("action", [Action.DISLIKE, Action.NOT_FOR_ME])
def test_negative_actions_penalize(action: Action) -> None:
    p = HistoryParams(w_pop=1.0, w_sim=0, w_coll=0, w_people=0, w_era=0, w_neg=0.5)
    src = _source(p, xn=_xn((2, 8)))
    assert _top(src, [(8, action)])[:4] == [1, 3, 4, 2]


@pytest.mark.parametrize("action", [Action.LIKE, Action.WATCHLIST, Action.SKIP])
def test_other_actions_do_not_penalize(action: Action) -> None:
    p = HistoryParams(w_pop=1.0, w_sim=0, w_coll=0, w_people=0, w_era=0, w_neg=0.5)
    src = _source(p, xn=_xn((2, 8)))
    assert _top(src, [(8, action)]) == [1, 2, 3, 4, 5, 6, 7, 9]


def test_penalty_uses_last_action() -> None:
    p = HistoryParams(w_pop=1.0, w_sim=0, w_coll=0, w_people=0, w_era=0, w_neg=0.5)
    src = _source(p, xn=_xn((2, 8)))
    # re-rated from dislike to like: no penalty any more
    assert _top(src, [(8, Action.DISLIKE), (8, Action.LIKE)])[:2] == [1, 2]


def test_w_neg_zero_and_boosts_from_dislikes_is_the_old_rule() -> None:
    items = _items()
    state = _state([(8, Action.DISLIKE), (7, Action.LIKE)])
    meta = _meta(items, collections={8: 5, 6: 5})
    cand = np.arange(5, dtype=np.int64)
    old = HistoryParams()
    assert old.w_neg == 0.0 and old.boost_from_dislikes
    a = history_scores(state, items, _xn((3, 8)), meta, old, cand)
    b = history_scores(state, items, _xn((3, 8)), meta, HistoryParams(w_neg=0.0), cand)
    np.testing.assert_array_equal(a, b)
    assert a[2] > items.popularity_pct[2]  # film 3 is boosted by the disliked film


def test_feedback_films_never_returned() -> None:
    fb = [
        (8, Action.LIKE),
        (7, Action.WATCHLIST),
        (1, Action.SKIP),
        (2, Action.NOT_FOR_ME),
    ]
    got = _source(HistoryParams()).next_cards(_state(fb), 20)
    assert set(_ids(got)).isdisjoint({8, 7, 1, 2})
    assert len(got) == N - 4


def test_last_action_wins() -> None:
    items = _items()
    p = HistoryParams(w_sim=0, w_coll=0.3, w_people=0, w_era=0, **_BOOST)  # type: ignore[arg-type]
    src = _source(p, _meta(items, collections={8: 5, 7: 5}))
    assert _top(src, [(8, Action.LIKE), (8, Action.WATCHLIST)]) == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        9,
    ]
    assert _top(src, [(8, Action.WATCHLIST), (8, Action.LIKE)])[0] == 7


def test_feedback_films_outside_index_are_ignored() -> None:
    items = _items()
    got = _source(HistoryParams()).next_cards(_state([(999, Action.LIKE)]), 5)
    assert _ids(got) == _ids(PopularityPolicy(items).next_cards(_state([]), 5))


# ---- anchors, cap, pop scale ---------------------------------------------


def test_max_anchors_keeps_most_recent_only() -> None:
    # 7 is similar to 8 only. 8 was seen first, 9 after it.
    fb = [(8, Action.LIKE), (9, Action.LIKE)]
    base = dict(
        w_sim=0.3, w_coll=0, w_people=0, w_era=0, w_pop=0.1, max_per_collection=0
    )
    xn = _xn((7, 8))
    both = _source(HistoryParams(max_anchors=2, **base), xn=xn)  # type: ignore[arg-type]
    only_recent = _source(HistoryParams(max_anchors=1, **base), xn=xn)  # type: ignore[arg-type]
    assert _top(both, fb)[0] == 7
    assert _top(only_recent, fb) == [1, 2, 3, 4, 5, 6, 7]


def test_collection_cap_holds_and_zero_disables_it() -> None:
    items = _items()
    meta = _meta(items, collections={1: 9, 2: 9, 3: 9})
    state = _state([])
    capped = _source(HistoryParams(max_per_collection=2), meta).next_cards(state, N)
    assert _ids(capped) == [1, 2, 4, 5, 6, 7, 8, 9]  # 3 dropped, others fill in
    free = _source(HistoryParams(max_per_collection=0), meta).next_cards(state, N)
    assert _ids(free) == list(range(1, N + 1))


def test_cap_leaves_collectionless_films_alone() -> None:
    items = _items()
    meta = _meta(items, collections={1: 9, 2: 9})
    got = _source(HistoryParams(max_per_collection=1), meta).next_cards(_state([]), 4)
    assert _ids(got) == [1, 3, 4, 5]


def test_w_pop_scale_scales_popularity_term() -> None:
    p = HistoryParams(
        w_pop=1.0, w_sim=0.3, w_coll=0, w_people=0, w_era=0, max_per_collection=0
    )
    src = _source(p, xn=_xn((7, 8)))
    fb = [(8, Action.LIKE)]
    full = _ids(src.rank(_state(fb), 7))
    none = _ids(src.rank(_state(fb), 7, w_pop_scale=0.0))
    assert full[0] == 1 and 7 != full[0]
    assert none == [7, 1, 2, 3, 4, 5, 6]
    half = {
        c.movie_id: (c.score or 0.0) for c in src.rank(_state(fb), 7, w_pop_scale=0.5)
    }
    unit = {c.movie_id: (c.score or 0.0) for c in src.rank(_state(fb), 7)}
    assert half[1] == pytest.approx(unit[1] / 2)


def test_cards_are_distinct_floats_capped_at_n() -> None:
    cards = _source(HistoryParams()).next_cards(_state([(8, Action.LIKE)]), 3)
    assert len(cards) == 3 and len(set(_ids(cards))) == 3
    assert all(isinstance(c.score, float) for c in cards)
    assert _source(HistoryParams()).next_cards(_state([]), 0) == []


# ---- policy contract -----------------------------------------------------


def test_deterministic() -> None:
    items = _items()
    src = _source(HistoryParams(), _meta(items, collections={1: 3, 2: 3}), _xn((7, 8)))
    state = _state(
        [(8, Action.LIKE), (9, Action.SEEN_NEUTRAL), (3, Action.SKIP)], seed=4
    )
    assert src.next_cards(state, 5) == src.next_cards(state, 5)


def test_satisfies_policy_contract_in_simulator() -> None:
    items = _items()
    src = _source(HistoryParams(), _meta(items, collections={1: 3, 2: 3}), _xn((7, 8)))
    user = SimUser(
        user_id=1,
        cutoff_ts=100,
        pre={9: 5.0, 8: 1.0, 7: 3.0},
        post=frozenset({1, 2}),
    )
    shown = run_session(src, user, items.movie_ids, batch_size=3, n_rounds=2, seed=0)
    assert len(shown) == 6  # run_session validates the contract (ValueError)


def test_constructor_checks_alignment() -> None:
    items = _items()
    with pytest.raises(ValueError):
        HistorySource(items, _xn()[:5], _meta(items))
    other = ItemIndex(
        movie_ids=np.arange(1, 4, dtype=np.int64),
        popularity=np.ones(3),
        release_ts=np.zeros(3, dtype=np.int64),
        genres=np.zeros((3, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError):
        HistorySource(items, _xn(), _meta(other))


# ---- params --------------------------------------------------------------


def test_from_cfg_round_trip() -> None:
    cfg = {
        "w_pop": 0.5,
        "w_sim": 0.4,
        "w_coll": 0.1,
        "w_people": 0.05,
        "w_era": 0.0,
        "max_anchors": 7,
        "max_per_collection": 3,
    }
    p = HistoryParams.from_cfg(cfg)
    assert p == HistoryParams(**cfg)  # type: ignore[arg-type]
    assert isinstance(p.max_anchors, int) and isinstance(p.w_pop, float)
    assert HistoryParams.from_cfg({}) == HistoryParams()


def test_from_cfg_dislike_fields() -> None:
    p = HistoryParams.from_cfg({"w_neg": 0.5, "boost_from_dislikes": False})
    assert p.w_neg == 0.5 and p.boost_from_dislikes is False
    with pytest.raises(ValueError, match="w_neg"):
        HistoryParams.from_cfg({"w_neg": -0.1})
    with pytest.raises(ValueError, match="boost_from_dislikes"):
        HistoryParams.from_cfg({"boost_from_dislikes": "no"})


def test_from_cfg_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="w_typo"):
        HistoryParams.from_cfg({"w_pop": 1.0, "w_typo": 2.0})


# ---- ItemMeta ------------------------------------------------------------


def test_item_meta_from_frames() -> None:
    items = ItemIndex(
        movie_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        popularity=np.ones(4),
        release_ts=np.array(
            [_ts(1994), _NO_RELEASE, _ts(1999), _ts(2000)], dtype=np.int64
        ),
        genres=np.zeros((4, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )
    collections = pd.DataFrame({"movie_id": [30, 10, 999], "collection_id": [7, 3, 8]})
    crew = pd.DataFrame(
        {
            "movie_id": [10, 10, 20, 999],
            "person_id": [1, 2, 3, 4],
            "job": ["Director", "Producer", "Director", "Director"],
        }
    )
    cast = pd.DataFrame(
        {
            "movie_id": [10, 10, 10, 30, 999],
            "person_id": [1, 5, 6, 5, 7],  # person 1 is also a top-billed actor of 10
            "cast_order": [1.0, 2.0, 3.0, 0.0, 0.0],
        }
    )
    meta = ItemMeta.from_frames(items, collections, crew, cast)
    np.testing.assert_array_equal(meta.collection, [3, -1, 7, -1])
    np.testing.assert_array_equal(meta.decade, [1990, -1, 1990, 2000])
    dense = meta.people.toarray()
    # columns = persons 1, 3, 5 (producer 2, cast_order 3 person 6 and the
    # film outside the index are ignored)
    assert dense.shape == (4, 3) and meta.people.dtype == np.float32
    np.testing.assert_array_equal(dense, [[1, 0, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0]])


def test_item_meta_empty_frames() -> None:
    items = _items()
    meta = _meta(items)
    assert (meta.collection == -1).all()
    assert meta.people.shape == (N, 0)
    assert (meta.decade == 2000).all()
