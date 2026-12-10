from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from apps.eval.simulator import SimUser, run_session
from apps.features.io import normalized_rows
from apps.recsys.deck.discovery import DiscoverySource
from apps.recsys.deck.explore import ExploreParams, ExploreSource
from apps.recsys.deck.history import HistorySource
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.deck.mixer import (
    POLICY_VERSION,
    DeckPolicy,
    MixParams,
    build_deck_policy,
    history_share,
    quotas,
)
from apps.recsys.deck.niche import NicheParams
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, Card, UserState

L, D, S = Action.LIKE, Action.DISLIKE, Action.SKIP
NEUTRAL = Action.SEEN_NEUTRAL
N_FILMS = 300
SOURCES = {"history", "discovery", "explore"}
ROOT = Path(__file__).resolve().parents[1]


def _world(
    n: int = N_FILMS,
) -> tuple[ItemIndex, sp.csr_matrix, ItemMeta]:
    """n films. Topic axis i % 6 plus a little noise, 4 genres, 4 decades.
    The first 60 films form 10 collections of 6 and are the most popular, so
    the collection cap binds."""
    rng = np.random.default_rng(7)
    dense = np.zeros((n, 16))
    dense[np.arange(n), np.arange(n) % 6] = 1.0
    dense[:, 6:] = rng.random((n, 10)) * 0.3
    Xn = normalized_rows(sp.csr_matrix(dense, dtype=np.float32))
    pop = rng.random(n)
    pop[:60] += 1.0
    genres = np.zeros((n, 4), dtype=bool)
    genres[np.arange(n), np.arange(n) % 4] = True
    genres[::5, (np.arange(0, n, 5) + 1) % 4] = True
    items = ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=pop,
        release_ts=np.zeros(n, dtype=np.int64),
        genres=genres,
        genre_ids=np.array([1, 2, 3, 4], dtype=np.int64),
    )
    collection = np.full(n, -1, dtype=np.int64)
    collection[:60] = np.arange(60) // 6
    meta = ItemMeta(
        collection=collection,
        people=sp.csr_matrix((n, 0), dtype=np.float32),
        decade=np.array([1980 + 10 * ((i // 4) % 4) for i in range(n)], dtype=np.int64),
    )
    return items, Xn, meta


def _deck(
    world: tuple[ItemIndex, sp.csr_matrix, ItemMeta] | None = None,
    mix: MixParams = MixParams(),  # noqa: B008
    niche: NicheParams = NicheParams(),  # noqa: B008
    explore: ExploreParams = ExploreParams(),  # noqa: B008
) -> DeckPolicy:
    items, Xn, meta = world or _world()
    return DeckPolicy(
        items,
        Xn,
        meta,
        HistorySource(items, Xn, meta),
        DiscoverySource(items, Xn, niche=niche),
        ExploreSource(items, meta, explore),
        mix,
        niche,
    )


def _state(
    feedback: list[tuple[int, Action]] | None = None,
    eligible: np.ndarray | None = None,
    seed: int = 0,
) -> UserState:
    ids = np.arange(1, N_FILMS + 1, dtype=np.int64) if eligible is None else eligible
    return UserState(user_id=3, eligible=ids, feedback=feedback or [], seed=seed)


def _taste_feedback() -> list[tuple[int, Action]]:
    """Likes on topic 0 and 1 films, dislikes on topic 2, a few skips."""
    fb: list[tuple[int, Action]] = [(m, L) for m in range(61, 121, 6)]
    fb += [(m, L) for m in range(62, 122, 6)]
    fb += [(m, D) for m in range(63, 93, 6)]
    fb += [(m, S) for m in range(200, 206)]
    return fb


def _ids(cards: list[Card]) -> list[int]:
    return [c.movie_id for c in cards]


def _check_batch(
    cards: list[Card], meta: ItemMeta, state: UserState, n: int, cap: int = 2
) -> None:
    ids = _ids(cards)
    assert len(ids) == n
    assert len(set(ids)) == n
    assert set(ids).isdisjoint(state.shown)
    assert set(ids) <= set(state.eligible.tolist())
    assert {c.source for c in cards} <= SOURCES
    assert all(isinstance(c.score, float) for c in cards)
    coll = Counter(int(meta.collection[m - 1]) for m in ids)
    coll.pop(-1, None)
    assert all(k <= cap for k in coll.values())


# ------------------------------------------------------------ history_share


def _fb(actions: list[Action]) -> UserState:
    return UserState(
        1, np.arange(1, 5, dtype=np.int64), [(i + 1, a) for i, a in enumerate(actions)]
    )


def test_history_share_start_below_window_and_when_not_adaptive() -> None:
    mix = MixParams()
    assert history_share(_fb([L] * 49), mix) == 0.7
    assert history_share(_fb([]), mix) == 0.7
    fixed = replace(mix, adaptive=False)
    assert history_share(_fb([L] * 80), fixed) == 0.7
    assert history_share(_fb([S] * 80), fixed) == 0.7


def test_history_share_follows_seen_yield_within_bounds() -> None:
    mix = MixParams()
    assert history_share(_fb([L] * 50), mix) == pytest.approx(0.8)
    assert history_share(_fb([S] * 50), mix) == pytest.approx(0.3)
    # 20% seen, yield_ref 0.5 -> 40% of the way
    quarter = [L] * 10 + [Action.WATCHLIST] * 40
    assert history_share(_fb(quarter), mix) == pytest.approx(0.5)
    # dislike and seen_neutral count as seen; watchlist / not_for_me do not
    mixed = [L, D, NEUTRAL] + [Action.WATCHLIST, Action.NOT_FOR_ME] * 3 + [S]
    assert len(mixed) == 10  # 3 of 10 seen -> y = 0.3, 60% of the way
    assert history_share(_fb(mixed * 5), mix) == pytest.approx(0.6)


def test_history_share_uses_only_the_last_window() -> None:
    mix = MixParams()
    assert history_share(_fb([S] * 50 + [L] * 50), mix) == pytest.approx(0.8)
    assert history_share(_fb([L] * 50 + [S] * 50), mix) == pytest.approx(0.3)
    values = [history_share(_fb([S] * 60 + [L] * k), mix) for k in range(0, 40, 5)]
    assert values == sorted(values)
    assert all(0.3 <= v <= 0.8 for v in values)


# ------------------------------------------------------------------ quotas


def test_quotas_sum_to_n_and_are_non_negative() -> None:
    mix = MixParams()
    for n in range(1, 26):
        for h in (0.0, 0.3, 0.5, 0.7, 0.8, 1.0):
            q = quotas(n, h, mix)
            assert sum(q) == n
            assert min(q) >= 0
    # explore keeps its start share even when history takes everything else
    assert quotas(20, 1.0, mix) == (20, 0, 0)


def test_quotas_values() -> None:
    mix = MixParams()
    assert quotas(20, 0.7, mix) == (14, 4, 2)
    assert quotas(20, 0.8, mix) == (16, 2, 2)
    assert quotas(20, 0.3, mix) == (6, 12, 2)
    assert quotas(5, 0.7, mix) == (4, 0, 1)  # halves round up
    assert quotas(0, 0.7, mix) == (0, 0, 0)


# ------------------------------------------------------------------- batch


def test_cold_start_batch_has_the_start_mix() -> None:
    world = _world()
    cards = _deck(world).next_cards(_state(), 20)
    _check_batch(cards, world[2], _state(), 20)
    assert Counter(c.source for c in cards) == {
        "history": 14,
        "discovery": 4,
        "explore": 2,
    }


def test_batch_with_feedback_and_collection_cap_across_sources() -> None:
    world = _world()
    state = _state(_taste_feedback())
    cards = _deck(world).next_cards(state, 20)
    _check_batch(cards, world[2], state, 20)
    # cap binds: the popular collection films would otherwise fill the deck
    coll = [int(world[2].collection[m - 1]) for m in _ids(cards)]
    assert sum(c >= 0 for c in coll) > 0
    assert max(Counter(c for c in coll if c >= 0).values()) <= 2

    tight = _deck(world, replace(MixParams(), max_per_collection=1))
    _check_batch(tight.next_cards(state, 20), world[2], state, 20, cap=1)


def test_minority_sources_are_spread_through_the_batch() -> None:
    cards = _deck().next_cards(_state(), 20)
    sources = [c.source for c in cards]
    assert sources[0] == "history"
    assert "discovery" in sources[:5]
    assert "explore" in sources[:10]
    assert "explore" in sources[10:]


def test_n_larger_than_candidates_and_empty_candidates() -> None:
    eligible = np.arange(100, 107, dtype=np.int64)  # no collections
    cards = _deck().next_cards(_state(eligible=eligible), 20)
    assert sorted(_ids(cards)) == list(range(100, 107))
    assert _deck().next_cards(_state(eligible=eligible), 0) == []
    done = _state([(m, S) for m in range(100, 107)], eligible)
    assert _deck().next_cards(done, 5) == []


def test_deterministic() -> None:
    deck = _deck()
    state = _state(_taste_feedback())
    first = deck.next_cards(state, 20)
    assert first == deck.next_cards(state, 20)
    assert first == _deck().next_cards(_state(_taste_feedback()), 20)


# --------------------------------------------------------------------- MMR


def test_mmr_pushes_down_a_near_duplicate() -> None:
    n = 12
    dense = np.eye(n)
    dense[1, 0] = 10.0  # film 2 is a near duplicate of film 1
    Xn = normalized_rows(sp.csr_matrix(dense, dtype=np.float32))
    items = ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.arange(n, 0, -1, dtype=np.float64),  # id 1 most popular
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )
    meta = ItemMeta(
        collection=np.full(n, -1, dtype=np.int64),
        people=sp.csr_matrix((n, 0), dtype=np.float32),
        decade=np.full(n, 2000, dtype=np.int64),
    )
    only_history = MixParams(start=(1.0, 0.0, 0.0), adaptive=False)
    state = UserState(1, items.movie_ids, [], 0)
    relevance = _deck((items, Xn, meta), replace(only_history, mmr_lambda=1.0))
    diverse = _deck((items, Xn, meta), replace(only_history, mmr_lambda=0.5))
    assert _ids(relevance.next_cards(state, 3)) == [1, 2, 3]
    assert _ids(diverse.next_cards(state, 3)) == [1, 3, 4]


# ---------------------------------------------------------------- fallback


def test_fallback_fills_when_the_explore_pool_is_too_small() -> None:
    world = _world()
    state = _state(_taste_feedback())
    # Only the single most popular film passes min_pop_pct = 1.0, so explore
    # can deliver at most one of its two cards.
    deck = _deck(world, explore=ExploreParams(min_pop_pct=1.0))
    cards = deck.next_cards(state, 20)
    _check_batch(cards, world[2], state, 20)
    assert Counter(c.source for c in cards)["explore"] <= 1


def test_fallback_when_few_candidates_remain() -> None:
    world = _world()
    eligible = np.arange(100, 100 + 25, dtype=np.int64)  # no collections
    state = _state(eligible=eligible)
    cards = _deck(world).next_cards(state, 20)
    _check_batch(cards, world[2], state, 20)


def test_fallback_reaches_n_when_collections_crowd_the_pools() -> None:
    world = _world()
    # Every candidate is in a collection of 6 and only 10 collections exist:
    # at most 20 films satisfy the cap, and the batch must find all of them.
    eligible = np.arange(1, 61, dtype=np.int64)
    state = _state(eligible=eligible)
    cards = _deck(world).next_cards(state, 20)
    _check_batch(cards, world[2], state, 20)
    assert len(set(int(world[2].collection[m - 1]) for m in _ids(cards))) == 10


# ------------------------------------------------------------- integration


def _sim_user(world: tuple[ItemIndex, sp.csr_matrix, ItemMeta]) -> SimUser:
    rng = np.random.default_rng(11)
    movies = rng.permutation(np.arange(1, N_FILMS + 1))
    pre = {
        int(m): float(r) for m, r in zip(movies[:90], rng.choice([1.0, 3.0, 4.5], 90))
    }
    post = frozenset(int(m) for m in movies[90:120])
    return SimUser(user_id=5, cutoff_ts=1000, pre=pre, post=post)


@pytest.mark.parametrize(
    ("adaptive", "niche"),
    [(True, False), (False, False), (True, True)],
    ids=["adaptive", "fixed", "niche"],
)
def test_session_never_repeats_a_film_and_respects_the_caps(
    adaptive: bool, niche: bool
) -> None:
    world = _world()
    items, _, meta = world
    mix = replace(MixParams(), adaptive=adaptive, window=30)
    policy = _deck(world, mix, NicheParams(enabled=niche))
    user = _sim_user(world)
    shown = run_session(policy, user, items.movie_ids, 20, 10, seed=0)

    ids = [s.movie_id for s in shown]
    assert len(ids) == 200
    assert len(set(ids)) == len(ids)  # no resolved film is ever repeated
    for rnd in range(10):
        batch = [s for s in shown if s.round == rnd]
        assert len(batch) == 20
        assert sum(s.source in SOURCES for s in batch) == 20
        coll = Counter(int(meta.collection[s.movie_id - 1]) for s in batch)
        coll.pop(-1, None)
        assert all(k <= 2 for k in coll.values())
    assert {s.source for s in shown} == SOURCES


# ---------------------------------------------------------- build / params


def _deck_cfg() -> dict[str, Any]:
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["deck"]
    assert isinstance(cfg, dict)
    return cfg


def test_build_deck_policy_from_params_yaml() -> None:
    items, Xn, meta = _world()
    cfg = _deck_cfg()
    deck = build_deck_policy(items, Xn, meta, cfg)
    assert deck.name == POLICY_VERSION == "deck-v1"
    assert deck.mix == MixParams()
    fixed = build_deck_policy(items, Xn, meta, cfg, adaptive=False)
    assert fixed.name == "deck-fixed" and not fixed.mix.adaptive
    named = build_deck_policy(items, Xn, meta, cfg, adaptive=False, name="x")
    assert named.name == "x"
    state = _state(_taste_feedback())
    _check_batch(deck.next_cards(state, cfg["batch_size"]), meta, state, 20)


def test_build_deck_policy_rejects_unknown_keys() -> None:
    items, Xn, meta = _world()
    cfg = _deck_cfg()
    with pytest.raises(ValueError, match="unknown deck keys"):
        build_deck_policy(items, Xn, meta, {**cfg, "mixer": {}})
    with pytest.raises(ValueError, match="unknown mix params"):
        build_deck_policy(items, Xn, meta, {**cfg, "mix": {**cfg["mix"], "lambda": 1}})
    with pytest.raises(ValueError, match="unknown explore params"):
        build_deck_policy(items, Xn, meta, {**cfg, "explore": {"min_pop": 0.1}})


def test_mix_params_from_cfg() -> None:
    assert MixParams.from_cfg(_deck_cfg()["mix"]) == MixParams()
    assert MixParams.from_cfg({}) == MixParams()
    assert MixParams.from_cfg({"start": [0.5, 0.3, 0.2]}).start == (0.5, 0.3, 0.2)
    bad: list[dict[str, Any]] = [
        {"start": [0.5, 0.5]},
        {"start": [0.5, 0.5, 0.5]},
        {"start": [1.2, -0.1, -0.1]},
        {"start": "abc"},
        {"adaptive": 1},
        {"window": 0},
        {"pool_factor": 0},
        {"max_per_collection": -1},
        {"min_history": 0.9, "max_history": 0.5},
        {"max_history": 1.5},
        {"yield_ref": 0.0},
        {"mmr_lambda": 1.5},
    ]
    for cfg in bad:
        with pytest.raises(ValueError):
            MixParams.from_cfg(cfg)
    with pytest.raises(ValueError, match="unknown mix params"):
        MixParams.from_cfg({"lambda": 0.5})
