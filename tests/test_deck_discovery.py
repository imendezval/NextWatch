from dataclasses import asdict

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

import apps.recsys.deck.discovery as discovery_mod
from apps.eval.simulator import SimUser, rank_for_user, run_session
from apps.features.io import ItemVectors, normalized_rows
from apps.recsys.baselines import PopularityPolicy
from apps.recsys.deck.discovery import (
    DiscoveryParams,
    DiscoverySource,
    discovery_scores,
)
from apps.recsys.deck.profile import ProfileParams, build_profile
from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy
from apps.recsys.policy import Action, Card, UserState

L, D, W, N, S = (  # like, dislike, watchlist, not_for_me, skip
    Action.LIKE,
    Action.DISLIKE,
    Action.WATCHLIST,
    Action.NOT_FOR_ME,
    Action.SKIP,
)
NEUTRAL = Action.SEEN_NEUTRAL
NO_POP = DiscoveryParams(w_pop=0.0)


def _items(popularity: np.ndarray) -> ItemIndex:
    n = len(popularity)
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.asarray(popularity, dtype=np.float64),
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _setup(
    dense: np.ndarray, popularity: np.ndarray | None = None
) -> tuple[ItemIndex, sp.csr_matrix]:
    n = len(dense)
    pop = np.arange(n, 0, -1, dtype=np.float64) if popularity is None else popularity
    return _items(pop), normalized_rows(sp.csr_matrix(dense, dtype=np.float32))


def _state(
    feedback: list[tuple[int, Action]],
    n: int,
    eligible: list[int] | None = None,
    seed: int = 0,
) -> UserState:
    ids = np.arange(1, n + 1, dtype=np.int64) if eligible is None else eligible
    return UserState(
        user_id=1,
        eligible=np.asarray(ids, dtype=np.int64),
        feedback=feedback,
        seed=seed,
    )


def _ids(cards: list[Card]) -> list[int]:
    return [c.movie_id for c in cards]


def _score_of(cards: list[Card], movie_id: int) -> float:
    score = next(c.score for c in cards if c.movie_id == movie_id)
    assert score is not None
    return score


# ---------------------------------------------------------------- interests


def _two_group_data() -> tuple[ItemIndex, sp.csr_matrix, KnnPolicy]:
    """Films 1-6 around axis 0, 7-12 around axis 1, 13 midway between."""
    rng = np.random.default_rng(3)
    dense = np.zeros((13, 5))
    dense[:6, 0] = 1.0
    dense[6:12, 1] = 1.0
    dense[12, :2] = 1.0
    dense[:, 2:] = np.abs(rng.normal(0.0, 0.05, (13, 3)))
    items, Xn = _setup(dense, np.full(13, 5.0))
    vectors = ItemVectors(
        movie_ids=items.movie_ids,
        X=sp.csr_matrix(dense, dtype=np.float32),
        blocks={"text": slice(0, 5)},
        missing={"text": np.zeros(13, dtype=bool)},
        weights={"text": 1.0},
    )
    return items, Xn, KnnPolicy(items, vectors)


def test_two_interests_get_cards_from_both_groups() -> None:
    items, Xn, knn = _two_group_data()
    likes: list[tuple[int, Action]] = [(i, L) for i in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)]
    state = _state(likes, 13)

    cards = DiscoverySource(items, Xn, NO_POP).next_cards(state, 3)
    assert set(_ids(cards)[:2]) == {6, 12}  # one from each group
    assert _ids(cards)[2] == 13  # the in-between film comes last

    # A single centroid sits between the groups, so kNN ranks film 13 first.
    assert knn.next_cards(state, 3)[0].movie_id == 13


# ---------------------------------------------------------------- penalties


def _anchor_data() -> tuple[ItemIndex, sp.csr_matrix]:
    """Film 1 = e0 (anchor). Candidates by cosine to it: film 2 = 0.8
    (inside the dislike radius 0.6), film 3 = 0.5 (outside), film 4 = 0."""
    dense = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.5, 0.0, np.sqrt(0.75)],
            [0.0, 1.0, 0.0],
        ]
    )
    return _setup(dense)


def test_dislike_penalty_values_and_radius() -> None:
    items, Xn = _anchor_data()
    state = _state([(1, D)], 4)
    cards = DiscoverySource(items, Xn, NO_POP).next_cards(state, 3)
    assert _ids(cards) == [4, 3, 2]
    assert _score_of(cards, 4) == pytest.approx(0.0, abs=1e-6)
    assert _score_of(cards, 3) == pytest.approx(-0.5 * 0.5, abs=1e-6)  # soft only
    assert _score_of(cards, 2) == pytest.approx(-(0.5 * 0.8 + 1.0), abs=1e-6)

    # The radius term is exactly radius_penalty.
    no_radius = DiscoveryParams(w_pop=0.0, radius_penalty=0.0)
    soft = DiscoverySource(items, Xn, no_radius).next_cards(state, 3)
    assert _score_of(cards, 2) - _score_of(soft, 2) == pytest.approx(-1.0, abs=1e-6)
    assert _score_of(cards, 3) == pytest.approx(_score_of(soft, 3), abs=1e-9)


def test_penalty_is_not_a_ban() -> None:
    items, Xn = _anchor_data()
    state = _state([(1, D)], 4, eligible=[1, 2])
    cards = DiscoverySource(items, Xn, NO_POP).next_cards(state, 5)
    assert _ids(cards) == [2]
    assert _score_of(cards, 2) < -1.0


def test_penalty_takes_the_worst_anchor_not_the_sum() -> None:
    items, Xn = _anchor_data()
    # Two dislikes: film 1 (cos 0.8 to film 2) and film 4 (cos 0.6 to film 2).
    cards = DiscoverySource(items, Xn, NO_POP).next_cards(
        _state([(1, D), (4, D)], 4), 2
    )
    assert _score_of(cards, 2) == pytest.approx(-(0.5 * 0.8 + 1.0), abs=1e-6)


def test_not_for_me_is_weaker_and_wider_than_dislike() -> None:
    # e0 and e1 are anchors; film 3 is close to e0 (cos 0.8), film 4 is close
    # to e1 (cos 0.8): same geometry. Film 5 is at cos 0.5 to e1 only, i.e.
    # between the not_for_me radius (0.45) and the dislike radius (0.6).
    dense = np.array(
        [
            [1.0, 0.0, 0.0],  # 1 anchor, dislike
            [0.0, 1.0, 0.0],  # 2 anchor, not_for_me
            [0.8, 0.0, 0.6],  # 3
            [0.0, 0.8, 0.6],  # 4
            [0.0, 0.5, np.sqrt(0.75)],  # 5
        ]
    )
    items, Xn = _setup(dense)
    src = DiscoverySource(items, Xn, NO_POP)
    cards = src.next_cards(_state([(1, D), (2, N)], 5), 3)
    assert _score_of(cards, 4) > _score_of(cards, 3)  # nfm anchor hurts less
    assert _score_of(cards, 3) == pytest.approx(-(0.5 * 0.8 + 1.0), abs=1e-6)
    assert _score_of(cards, 4) == pytest.approx(-0.5 * (0.5 * 0.8 + 1.0), abs=1e-6)

    # Film 5 is inside the nfm radius of film 2, but would be outside it if
    # film 2 were a dislike.
    as_nfm = _score_of(cards, 5)
    as_dislike = _score_of(src.next_cards(_state([(2, D)], 5), 4), 5)
    assert as_nfm == pytest.approx(-0.5 * (0.5 * 0.5 + 1.0), abs=1e-6)
    assert as_dislike == pytest.approx(-0.5 * 0.5, abs=1e-6)
    assert as_nfm < as_dislike  # the wider radius catches it


def test_penalty_subtracts_from_interest() -> None:
    items, Xn = _anchor_data()
    state = _state([(4, L), (1, D)], 4)
    cards = DiscoverySource(items, Xn, NO_POP).next_cards(state, 2)
    # film 2: interest 0.6 (cos to e1) minus the radius penalty of film 1.
    assert _score_of(cards, 2) == pytest.approx(0.6 - (0.5 * 0.8 + 1.0), abs=1e-6)
    assert _score_of(cards, 3) == pytest.approx(0.0 - 0.25, abs=1e-6)


# ------------------------------------------------------------- hard filters


def test_hard_filters() -> None:
    rng = np.random.default_rng(0)
    dense = np.abs(rng.normal(size=(12, 4)))
    items, Xn = _setup(dense)
    feedback: list[tuple[int, Action]] = [
        (1, L),
        (2, D),
        (3, NEUTRAL),
        (4, W),
        (5, N),
        (6, S),
    ]
    cards = DiscoverySource(items, Xn).next_cards(_state(feedback, 12), 50)
    assert sorted(_ids(cards)) == [7, 8, 9, 10, 11, 12]
    # A film that was skipped and then liked is still resolved.
    feedback2: list[tuple[int, Action]] = [(7, S), (7, L)]
    cards = DiscoverySource(items, Xn).next_cards(_state(feedback2, 12), 50)
    assert 7 not in _ids(cards) and len(cards) == 11


# --------------------------------------------------------------- popularity


def test_w_pop_and_scale() -> None:
    # Film 1 is the like (e0). Film 2 is close to it but unpopular; film 3 is
    # less close but the most popular film.
    dense = np.array([[1.0, 0.0], [1.0, 0.1], [1.0, 0.5]])
    items, Xn = _setup(dense, np.array([2.0, 1.0, 3.0]))
    pct = items.popularity_pct
    state = _state([(1, L)], 3)
    cos2, cos3 = 1 / np.sqrt(1.01), 1 / np.sqrt(1.25)

    def run(w_pop: float, scale: float = 1.0) -> list[Card]:
        src = DiscoverySource(items, Xn, DiscoveryParams(w_pop=w_pop))
        return src.rank(state, 2, scale)

    assert _ids(run(0.0)) == [2, 3]  # similarity decides
    assert _ids(run(0.4)) == [3, 2]  # popularity bonus flips the pair
    assert _ids(run(0.4, 0.0)) == [2, 3]  # scale 0 removes the bonus
    assert _ids(run(0.4, 0.1)) == [2, 3]
    assert run(0.0)[0].score == pytest.approx(cos2, abs=1e-6)
    assert _score_of(run(0.4), 3) == pytest.approx(cos3 + 0.4 * pct[2], abs=1e-6)
    assert _score_of(run(0.2, 2.0), 3) == pytest.approx(cos3 + 0.4 * pct[2], abs=1e-6)
    assert _score_of(run(0.4, 0.0), 3) == pytest.approx(cos3, abs=1e-6)


def test_cold_start_is_popularity_order() -> None:
    rng = np.random.default_rng(1)
    dense = np.abs(rng.normal(size=(10, 4)))
    pop = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 8.0, 2.0, 10.0, 4.0, 6.0])
    items, Xn = _setup(dense, pop)
    state = _state([], 10)
    want = _ids(PopularityPolicy(items).next_cards(state, 10))
    for params in (DiscoveryParams(), NO_POP):
        got = DiscoverySource(items, Xn, params).next_cards(state, 10)
        assert _ids(got) == want
    cards = DiscoverySource(items, Xn).next_cards(state, 3)
    assert [c.score for c in cards] == pytest.approx(
        [0.1 * items.popularity_pct[i - 1] for i in want[:3]]
    )
    # Skips and watchlist alone create no interest and no anchors.
    assert _ids(
        DiscoverySource(items, Xn, NO_POP).next_cards(_state([(8, S)], 10), 9)
    ) == [i for i in want if i != 8]


def test_ties_break_by_popularity_then_movie_id() -> None:
    dense = np.array([[1.0, 0.0]] * 5)
    pop = np.array([1.0, 3.0, 3.0, 2.0, 1.0])
    items, Xn = _setup(dense, pop)
    cards = DiscoverySource(items, Xn, NO_POP).next_cards(_state([(5, L)], 5), 4)
    assert _ids(cards) == [2, 3, 4, 1]


# -------------------------------------------------------- policy contract


def test_deterministic_and_n_edge_cases() -> None:
    rng = np.random.default_rng(2)
    items, Xn = _setup(np.abs(rng.normal(size=(30, 6))), rng.random(30) + 0.1)
    feedback: list[tuple[int, Action]] = (
        [(i, L) for i in range(1, 13)] + [(i, D) for i in range(13, 17)] + [(17, N)]
    )
    state = _state(feedback, 30, seed=5)
    a = DiscoverySource(items, Xn, seed=5).next_cards(state, 8)
    b = DiscoverySource(items, Xn, seed=5).next_cards(state, 8)
    assert a == b and len(a) == 8
    assert all(c.source == "discovery" and isinstance(c.score, float) for c in a)
    src = DiscoverySource(items, Xn, name="disco-x")
    assert src.name == "disco-x" and src.next_cards(state, 1)[0].source == "disco-x"
    assert src.next_cards(state, 0) == []
    assert len(src.next_cards(state, 500)) == 30 - 17
    assert DiscoverySource(items, Xn).next_cards(_state([], 30, eligible=[]), 5) == []
    # next_cards with niche disabled is rank(state, n).
    assert a == DiscoverySource(items, Xn, seed=5).rank(state, 8)
    # The prefix property: n cards are the first n of a longer list.
    longer = DiscoverySource(items, Xn, seed=5).next_cards(state, 20)
    assert longer[:8] == a


def test_policy_contract_via_simulator() -> None:
    dense = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.1],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    items, Xn = _setup(dense, np.array([1.0, 6.0, 5.0, 4.0, 3.0, 2.0]))
    src = DiscoverySource(items, Xn)
    eligible = items.movie_ids
    user = SimUser(
        user_id=3, cutoff_ts=100, pre={1: 5.0, 3: 1.0}, post=frozenset({2, 5})
    )
    cards = run_session(src, user, eligible, batch_size=2, n_rounds=3, seed=1)
    ids = [c.movie_id for c in cards]
    assert len(ids) == 6 and len(set(ids)) == 6
    assert {c.source for c in cards} == {"discovery"}
    ranked = rank_for_user(src, user, eligible, 3, seed=1)
    assert ranked[0] == 2 and not set(ranked) & {1, 3}


# ----------------------------------------- pruned ranking == full scoring


def _clustered(n_per: int = 400) -> tuple[ItemIndex, sp.csr_matrix, np.ndarray]:
    """Three clusters of films in 12 dimensions plus noise; random popularity."""
    rng = np.random.default_rng(11)
    n = 3 * n_per
    dense = np.abs(rng.normal(0.0, 0.1, (n, 12)))
    for g in range(3):
        dense[g * n_per : (g + 1) * n_per, g * 3 : g * 3 + 3] += rng.random((n_per, 3))
    items, Xn = _setup(dense, rng.random(n) * 100 + 1)
    return items, Xn, dense


def _full_order(
    src: DiscoverySource, state: UserState, n: int, scale: float
) -> list[tuple[int, float]]:
    items, Xn = src.items, src.Xn
    cand = state.candidates()
    rows = items.rows(cand)
    profile = build_profile(state, items, Xn, src.profile_params, src.seed)
    score = np.round(discovery_scores(profile, items, Xn, src.params, rows, scale), 9)
    order = np.lexsort((cand, -items.popularity[rows], -score))[:n]
    return [(int(cand[i]), float(score[i])) for i in order]


def test_rank_matches_scoring_every_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    items, Xn, _ = _clustered()
    rng = np.random.default_rng(4)
    src = DiscoverySource(items, Xn, DiscoveryParams(w_pop=0.2))
    evaluated: list[int] = []
    real = discovery_mod._penalty

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        evaluated.append(len(args[3]))
        return real(*args, **kwargs)

    monkeypatch.setattr(discovery_mod, "_penalty", spy)
    pruned = 0
    for trial in range(6):
        # Likes in cluster 0 (and 1 on odd trials); dislikes in clusters 1-2.
        likes = rng.choice(400, 12, replace=False) + 1
        if trial % 2:
            likes = np.concatenate([likes, rng.choice(400, 12, replace=False) + 401])
        dis = rng.choice(800, 10, replace=False) + 401
        dis = np.setdiff1d(dis, likes)
        nfm = rng.choice(1200, 5, replace=False) + 1
        fb: list[tuple[int, Action]] = [(int(m), L) for m in likes]
        fb += [(int(m), D) for m in dis if m not in likes]
        fb += [(int(m), N) for m in nfm if m not in likes and m not in dis]
        state = _state(fb, 1200)
        for n, scale in ((5, 1.0), (20, 0.5), (1, 1.0)):
            evaluated.clear()
            got = src.rank(state, n, scale)
            used = sum(evaluated)
            assert [(c.movie_id, c.score) for c in got] == _full_order(
                src, state, n, scale
            )
            pruned += used < len(state.candidates())
    assert pruned > 0  # the bound did skip work on at least some runs


def test_rank_matches_when_penalty_hits_every_candidate() -> None:
    # Everything near the anchors: the bound never prunes, all rows scored.
    items, Xn, _ = _clustered(100)
    fb: list[tuple[int, Action]] = [(i, D) for i in range(1, 30)]
    fb += [(i, L) for i in range(101, 106)]
    src = DiscoverySource(items, Xn)
    state = _state(fb, 300)
    got = src.rank(state, 10)
    assert [(c.movie_id, c.score) for c in got] == _full_order(src, state, 10, 1.0)


def test_profile_params_are_used() -> None:
    items, Xn = _anchor_data()
    state = _state([(1, D)], 4)
    strong = DiscoverySource(
        items, Xn, NO_POP, ProfileParams(w_dislike=2.0, dislike_radius=0.9)
    ).next_cards(state, 3)
    # Radius 0.9: film 2 (cos 0.8) is now outside it; weight 2 doubles the rest.
    assert _score_of(strong, 2) == pytest.approx(-2.0 * 0.5 * 0.8, abs=1e-6)


def test_xn_must_align_with_items() -> None:
    items, Xn = _anchor_data()
    with pytest.raises(ValueError, match="aligned"):
        DiscoverySource(items, Xn[:3])


# ----------------------------------------------------------------- from_cfg


def test_from_cfg() -> None:
    assert DiscoveryParams.from_cfg({}) == DiscoveryParams()
    assert DiscoveryParams.from_cfg(asdict(DiscoveryParams())) == DiscoveryParams()
    cfg = {"alpha": 0.25, "radius_penalty": 2, "w_pop": 0.05}
    assert DiscoveryParams.from_cfg(cfg) == DiscoveryParams(0.25, 2, 0.05)
    # The tuning grid is ignored ...
    with_grid = {**asdict(DiscoveryParams()), "w_pop_grid": [0.0, 0.05, 0.1]}
    assert DiscoveryParams.from_cfg(with_grid) == DiscoveryParams()
    # ... any other unknown key is an error.
    with pytest.raises(ValueError, match="unknown"):
        DiscoveryParams.from_cfg({"w_popp": 0.1})
    with pytest.raises(ValueError, match="w_popp"):
        DiscoveryParams.from_cfg({"w_pop_grid": [0.1], "w_popp": 0.1})
    for bad in ({"alpha": -1}, {"w_pop": -0.1}, {"radius_penalty": "x"}):
        with pytest.raises(ValueError):
            DiscoveryParams.from_cfg(bad)
