from dataclasses import asdict

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.features.io import normalized_rows
from apps.recsys.deck.discovery import DiscoveryParams, DiscoverySource
from apps.recsys.deck.niche import NicheParams, niche_score, w_pop_scale
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState

L, D, W, N, S = (
    Action.LIKE,
    Action.DISLIKE,
    Action.WATCHLIST,
    Action.NOT_FOR_ME,
    Action.SKIP,
)
NEUTRAL = Action.SEEN_NEUTRAL
ON = NicheParams(enabled=True)


def _items(n: int = 10) -> ItemIndex:
    """Film i has popularity i, so popularity_pct = (i - 1) / (n - 1)."""
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=np.arange(1, n + 1, dtype=np.float64),
        release_ts=np.zeros(n, dtype=np.int64),
        genres=np.zeros((n, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _state(feedback: list[tuple[int, Action]], n: int = 10) -> UserState:
    return UserState(
        user_id=1,
        eligible=np.arange(1, n + 1, dtype=np.int64),
        feedback=feedback,
        seed=0,
    )


def _u(m: float, n: int, p: NicheParams) -> float:
    return (n * (1 - m) + p.prior_strength * p.prior_u) / (n + p.prior_strength)


def test_obscure_user_gets_lower_scale_than_blockbuster_user() -> None:
    items = _items()
    obscure = _state([(1, L), (2, L), (3, L)])
    blockbuster = _state([(8, L), (9, L), (10, L)])
    s_obscure = w_pop_scale(obscure, items, ON)
    s_block = w_pop_scale(blockbuster, items, ON)
    assert s_obscure < s_block
    assert niche_score(obscure, items, ON) > niche_score(blockbuster, items, ON)
    assert 0.5 <= s_obscure < s_block <= 1.0


def test_score_and_scale_formula() -> None:
    items = _items()
    pct = items.popularity_pct
    state = _state([(2, L), (5, D), (7, NEUTRAL)])
    m = float(np.mean([pct[1], pct[4], pct[6]]))
    u = niche_score(state, items, ON)
    assert u == pytest.approx(_u(m, 3, ON))
    assert w_pop_scale(state, items, ON) == pytest.approx(
        np.clip(1 - ON.beta * u, ON.min_scale, 1.0)
    )


def test_shrinkage_toward_prior() -> None:
    items = _items(200)
    pct = items.popularity_pct
    # One film at the very top of the catalogue: 1 - m = 0.
    one = niche_score(_state([(200, L)], 200), items, ON)
    assert one == pytest.approx(_u(1.0, 1, ON))
    assert abs(one - ON.prior_u) < 0.05  # moved only a little from 0.5
    assert one < ON.prior_u
    # 100 obscure films: close to 1 - m.
    many = _state([(i, L) for i in range(1, 101)], 200)
    m = float(pct[:100].mean())
    u = niche_score(many, items, ON)
    assert u == pytest.approx(_u(m, 100, ON))
    assert abs(u - (1 - m)) < 0.05
    assert abs(u - ON.prior_u) > 0.2  # unlike the one-film case (0.045)


def test_no_seen_films_gives_prior() -> None:
    items = _items()
    for feedback in (
        [],
        [(1, W), (2, N), (3, S)],  # no seen action
        [(999, L)],  # not in the index
    ):
        state = _state(feedback)
        assert niche_score(state, items, ON) == ON.prior_u
        scale = w_pop_scale(state, items, ON)
        assert scale == pytest.approx(1 - ON.beta * ON.prior_u)
    p = NicheParams(enabled=True, prior_u=0.8, beta=0.5)
    assert niche_score(_state([]), items, p) == 0.8


def test_seen_means_last_action_in_seen_actions() -> None:
    items = _items()
    only_8 = niche_score(_state([(8, L)]), items, ON)
    # watchlist then like: seen. like then watchlist: not seen any more.
    assert niche_score(_state([(8, W), (8, L)]), items, ON) == pytest.approx(only_8)
    assert niche_score(_state([(8, L), (8, W)]), items, ON) == ON.prior_u
    # seen_neutral and dislike count as seen; each film counts once.
    assert niche_score(
        _state([(8, L), (8, D), (8, NEUTRAL)]), items, ON
    ) == pytest.approx(only_8)


def test_disabled_is_one_regardless_of_history() -> None:
    items = _items()
    off = NicheParams(enabled=False)
    for feedback in ([], [(1, L), (2, L)], [(10, L)]):
        assert w_pop_scale(_state(feedback), items, off) == 1.0
    assert NicheParams().enabled is False


def test_min_scale_clip() -> None:
    items = _items()
    # beta = 1 and an only-obscure history: 1 - beta*u is tiny; clipped.
    p = NicheParams(enabled=True, prior_strength=0.0, beta=1.0, min_scale=0.6)
    obscure = _state([(1, L), (2, L)])
    assert niche_score(obscure, items, p) > 0.9
    assert w_pop_scale(obscure, items, p) == 0.6
    # beta = 0: never lowers.
    flat = NicheParams(enabled=True, beta=0.0)
    assert w_pop_scale(obscure, items, flat) == 1.0
    # within the range it is not clipped.
    mid = NicheParams(enabled=True, prior_strength=0.0, beta=0.5, min_scale=0.1)
    u = niche_score(obscure, items, mid)
    assert w_pop_scale(obscure, items, mid) == pytest.approx(1 - 0.5 * u)


def test_from_cfg() -> None:
    assert NicheParams.from_cfg({}) == NicheParams()
    assert NicheParams.from_cfg(asdict(NicheParams())) == NicheParams()
    cfg = {"enabled": True, "prior_strength": 10, "beta": 0.25}
    p = NicheParams.from_cfg(cfg)
    assert p.enabled and p.prior_strength == 10 and p.beta == 0.25
    with pytest.raises(ValueError, match="unknown"):
        NicheParams.from_cfg({"betta": 0.5})
    for bad in (
        {"prior_u": 1.5},
        {"prior_u": -0.1},
        {"beta": 1.1},
        {"beta": -0.1},
        {"min_scale": 0.0},
        {"min_scale": 1.5},
        {"prior_strength": -1},
        {"enabled": "yes"},
        {"beta": "high"},
    ):
        with pytest.raises(ValueError):
            NicheParams.from_cfg(bad)


def test_discovery_with_niche_prefers_obscure_similar_film() -> None:
    # Films 1-3: obscure likes along axis 0. Film 4: obscure, very similar.
    # Film 5: the most popular film, less similar. Films 6-10: unrelated.
    dense = np.zeros((10, 3))
    dense[:3, 0] = 1.0
    dense[3] = [1.0, 0.1, 0.0]
    dense[4] = [1.0, 0.5, 0.0]
    dense[5:, 2] = 1.0
    items = ItemIndex(
        movie_ids=np.arange(1, 11, dtype=np.int64),
        popularity=np.array([1, 2, 3, 4, 10, 5, 6, 7, 8, 9], dtype=np.float64),
        release_ts=np.zeros(10, dtype=np.int64),
        genres=np.zeros((10, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )
    Xn = normalized_rows(sp.csr_matrix(dense))
    params = DiscoveryParams(w_pop=0.3)
    state = _state([(1, L), (2, L), (3, L)])
    niche = NicheParams(enabled=True, prior_strength=0.0, beta=1.0, min_scale=0.05)

    off = DiscoverySource(items, Xn, params).next_cards(state, 2)
    on = DiscoverySource(items, Xn, params, niche=niche).next_cards(state, 2)
    assert [c.movie_id for c in off] == [5, 4]  # popularity bonus wins
    assert [c.movie_id for c in on] == [4, 5]  # niche user: similarity wins

    # An explicit scale gives the same result as the niche setting.
    scale = w_pop_scale(state, items, niche)
    assert scale == pytest.approx(1 / 9)  # 1 - u = m, the mean pct of films 1-3
    manual = DiscoverySource(items, Xn, params).rank(state, 2, scale)
    assert [c.movie_id for c in manual] == [4, 5]
    assert [c.score for c in manual] == [c.score for c in on]
    # A blockbuster user keeps (nearly) the full bonus.
    block = _state([(5, L), (6, L), (7, L)])
    assert w_pop_scale(block, items, niche) > 2 * scale
